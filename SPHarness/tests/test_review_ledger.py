"""Tests for ``SPHarness/scripts/review_ledger.py``.

The ledger is the review loop's durable record of findings, decisions
and state history, and the place every loop rule lives.
These tests are its coverage contract: the gate does not measure
``scripts/`` coverage, so every transition-table row, every forbidden
class, every validation and reconciliation rule, every ``start-round``
branch, every ``next-round`` rule, every triage bucket and six
end-to-end scenarios each have a named test here.

Every test drives ``main()`` in-process against an isolated real git
repo under ``tmp_path`` (``_repo`` fixture — the env-isolation pattern of
``SPHarness/tests/_gitrepo.py``). Nothing reaches the network: the ``led``
fixture stands in for the sync with origin, the issue's labels and
``gh``; the tests of the sync itself use a bare repository as origin.
"""

from __future__ import annotations

import importlib
import io
import json
import runpy
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from SPHarness.tests._paths import HARNESS_SCRIPTS, HARNESS_TESTS
from SPHarness.tests._sample import SAMPLE_BASE, SAMPLE_IDENTITY, SAMPLE_NAMES

SCRIPT_PATH = HARNESS_SCRIPTS / "review_ledger.py"
ISSUE = 7
BRANCH = SAMPLE_NAMES.branch(ISSUE)
LEDGER_REL = SAMPLE_NAMES.ledger_path(ISSUE)
AXES = {"kind": "feature", "target": "product", "lane": "feature-product"}


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=str(repo), capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def _commit(repo: Path, path: str, text: str) -> str:
    """Write ``path`` (relative to ``repo``), commit it, return the new HEAD sha."""
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    _git(repo, "add", "--", path)
    _git(repo, "commit", "-q", "-m", f"edit {path}")
    return _head(repo)


def _head(repo: Path) -> str:
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def _repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for key in ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_OBJECT_DIRECTORY"):
        monkeypatch.delenv(key, raising=False)
    gitconfig = tmp_path / "gitconfig"
    gitconfig.write_text("")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(gitconfig))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", BRANCH)
    _git(repo, "config", "user.name", SAMPLE_IDENTITY[0])
    _git(repo, "config", "user.email", SAMPLE_IDENTITY[1])
    _commit(repo, "a.py", "one\n")
    return repo.resolve()


@pytest.fixture
def mod() -> ModuleType:
    return importlib.import_module("review_ledger")


def _finding(
    key: str = "C-1",
    *,
    source: str = "sph-review-edge-case-hunter",
    severity: str = "must-fix",
    where: str = "a.py:1",
    title: str = "a title",
    verdict: str | None = "CONFIRMED",
    evidence: str | None = "a.py:1",
    reproduces_when: str | None = "an input",
    graded: str | None = None,
    kind: str = "NEW",
    ref: str | None = None,
    note: str | None = None,
    needs_user: bool | None = None,
    settled: bool | None = None,
) -> dict[str, Any]:
    """A verified-mode finding; ``graded`` (the verifier's final severity) defaults to the reported one."""
    out: dict[str, Any] = {
        "key": key,
        "source": source,
        "severity": severity,
        "where": where,
        "title": title,
        "verdict": verdict,
        "evidence": evidence,
        "reproduces_when": reproduces_when,
        "graded": graded or severity,
        "relation": {"kind": kind, "ref": ref},
        "note": note,
    }
    if needs_user is not None:
        out["needs_user"] = needs_user
    if settled is not None:
        out["settled"] = settled
    return out


def _unverified(key: str = "C-1", **kw: Any) -> dict[str, Any]:
    """A fallback-mode finding: no verdict, and no ``graded`` (nothing was graded)."""
    out = _finding(key, verdict=None, evidence=None, reproduces_when=None, note="unverified", **kw)
    del out["graded"]
    return out


def _check(ref: str, status: str = "RESOLVED", evidence: str = "a.py:2") -> dict[str, Any]:
    return {"ref": ref, "status": status, "evidence": evidence}


def _obj(
    findings: list[dict[str, Any]] | None = None, checks: list[dict[str, Any]] | None = None, mode: str = "verified"
) -> dict[str, Any]:
    return {"mode": mode, "checks": checks or [], "findings": findings or []}


def _merged(count: int) -> list[dict[str, str]]:
    """``count`` reviewer findings as the agent pipes them to ``consolidate``, keyed ``C-1``… by the script."""
    one = {
        "source": "sph-review-edge-case-hunter",
        "severity": "must-fix",
        "where": "a.py:1",
        "title": "t",
        "body": "b",
    }
    return [dict(one) for _ in range(count)]


def _count_of(stdin: Any) -> int:
    """How many consolidated findings an ``add`` object stands for: its distinct keys."""
    findings = stdin.get("findings") if isinstance(stdin, dict) else None
    if not isinstance(findings, list):
        return 0
    return len({f["key"] for f in findings if isinstance(f, dict) and isinstance(f.get("key"), str)})


def _merged_for(stdin: Any) -> list[dict[str, str]]:
    """The reviewer findings an ``add`` object answers: as many, each with the title that its key carries there."""
    merged = _merged(_count_of(stdin))
    findings = stdin.get("findings") if isinstance(stdin, dict) else None
    titles = {f["key"]: f.get("title") for f in findings or [] if isinstance(f, dict) and isinstance(f.get("key"), str)}
    for i, item in enumerate(merged):
        title = titles.get(f"C-{i + 1}")
        if isinstance(title, str) and title.strip():
            item["title"] = title
    return merged


class FakeGh:
    """Stands in for ``review_ledger._gh``: canned answers, and the calls it got."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[str, ...], str | None]] = []
        self.body = "The PR description.\n"
        self.comments: list[dict[str, str]] = []

    def __call__(self, ctx: Any, *args: str, stdin: str | None = None) -> str:
        self.calls.append((args, stdin))
        assert args[:2] != ("pr", "diff"), "GitHub refuses the diff of a large PR (HTTP 406)"
        if args[:2] == ("pr", "comment"):
            self.comments.append({"body": stdin or ""})
            return ""
        if "baseRefName" in args:
            return f"{SAMPLE_BASE}\n"
        if "comments" in args:
            return json.dumps({"comments": self.comments})
        return self.body


class Ledger:
    """In-process driver for ``review_ledger.main`` against one repo."""

    def __init__(
        self, mod: ModuleType, repo: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.mod = mod
        self.repo = repo
        self.capsys = capsys
        self.monkeypatch = monkeypatch
        self.path = repo / LEDGER_REL
        self.consolidates = True
        self.gh = FakeGh()
        self.fork = ""  # the commit where the branch left the PR's base (``based`` sets it)
        # No network in these tests: the branch is "in sync" and left its base at its first commit, the lane is
        # feature × product.
        self.real = {name: getattr(mod, name) for name in ("_sync", "_task_axes", "_merge_base")}
        first = _head(repo)
        monkeypatch.setattr(mod, "_merge_base", lambda ctx, head: first)
        monkeypatch.setattr(mod, "_sync", lambda ctx: _head(repo))
        monkeypatch.setattr(mod, "_task_axes", lambda issue: dict(AXES))
        monkeypatch.setattr(mod, "_gh", self.gh)

    def __call__(self, cmd: str, *args: str, stdin: Any = None) -> tuple[int, Any]:
        if cmd == "add" and "--fallback" not in args and self.consolidates:
            # The round is consolidated first, as the agent does; a failure is left to ``add`` to report.
            self("consolidate", stdin=_merged_for(stdin))
        if stdin is not None:
            text = stdin if isinstance(stdin, str) else json.dumps(stdin)
            self.monkeypatch.setattr(sys, "stdin", io.StringIO(text))
        self.capsys.readouterr()
        code = self.mod.main([cmd, "--issue", str(ISSUE), "--root", str(self.repo), *args])
        out = self.capsys.readouterr().out
        try:
            return code, json.loads(out)
        except ValueError:
            return code, out

    def ok(self, cmd: str, *args: str, stdin: Any = None) -> Any:
        code, out = self(cmd, *args, stdin=stdin)
        assert code == 0, out
        return out

    def fail(self, cmd: str, *args: str, stdin: Any = None, code: int = 1) -> dict[str, Any]:
        got, out = self(cmd, *args, stdin=stdin)
        assert got == code, out
        assert isinstance(out, dict) and "error" in out, out
        return out

    # -- round plumbing ------------------------------------------------------

    def start(self, *extra: str) -> dict[str, Any]:
        return self.ok("start-round", *extra)

    def next(self) -> dict[str, Any]:
        return self.ok("next-round")

    def add(self, obj: dict[str, Any]) -> dict[str, Any]:
        return self.ok("add", stdin=obj)

    def consolidate(self, count: int) -> dict[str, Any]:
        """Consolidate ``count`` findings by hand; ``add`` then stops doing it for this ledger."""
        self.consolidates = False
        return self.ok("consolidate", stdin=_merged(count))

    def set(self, fid: str, to: str, by: str | None = None, note: str | None = None) -> dict[str, Any]:
        args = ["--id", fid, "--to", to]
        if by is not None:
            args += ["--by", by]
        if note is not None:
            args += ["--note", note]
        return self.ok("set", *args)

    def commit_ledger(self) -> None:
        """Commit the ledger by hand, when it is not committed yet (``close-round`` does it itself)."""
        if _git(self.repo, "status", "--porcelain", "--untracked-files=all", "--", LEDGER_REL):
            _git(self.repo, "add", "--", LEDGER_REL)
            _git(self.repo, "commit", "-q", "-m", "ledger", "--", LEDGER_REL)

    def round(
        self, obj: dict[str, Any], decisions: dict[str, tuple[str, str | None]] | None = None, *extra: str
    ) -> dict[str, Any]:
        """start-round → add → set each decision → close-round (it commits the ledger)."""
        self.start(*extra)
        result = self.add(obj)
        for fid, (to, by) in (decisions or {}).items():
            self.set(fid, to, by)
        self.ok("close-round")
        return result

    def data(self) -> dict[str, Any]:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def finding(self, fid: str) -> dict[str, Any]:
        return next(f for f in self.data()["findings"] if f["id"] == fid)

    def write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def led(mod: ModuleType, _repo: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> Ledger:
    return Ledger(mod, _repo, capsys, monkeypatch)


def _accepted_round1(led: Ledger) -> None:
    """Round 1 with F-001 accepted, committed, then a code push."""
    led.round(_obj([_finding()]), {"F-001": ("accepted", None)})
    _commit(led.repo, "a.py", "two\n")


# ---------------------------------------------------------------------------
# Transition table (D2) — one test per row
# ---------------------------------------------------------------------------


def test_transition_new_creates_open(led: Ledger) -> None:
    led.start()
    out = led.add(_obj([_finding()]))
    assert out["findings"] == {"C-1": {"id": "F-001", "effect": "new"}}
    f = led.finding("F-001")
    assert f["state"] == "open"
    assert f["relation"] is None
    assert f["history"] == [{"round": 1, "from": None, "to": "open", "note": "added"}]


def test_transition_flipflop_a_creates_new_open_finding(led: Ledger) -> None:
    _accepted_round1(led)
    led.start()
    out = led.add(_obj([_finding(kind="FLIP-FLOP", ref="F-001")], [_check("F-001")]))
    assert out["findings"]["C-1"] == {"id": "F-002", "effect": "flip-flop"}
    assert led.finding("F-002")["relation"] == {"kind": "FLIP-FLOP", "ref": "F-001"}
    assert led.finding("F-002")["state"] == "open"


def test_transition_open_to_accepted(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding()]))
    out = led.set("F-001", "accepted")
    assert out == {"id": "F-001", "state": "accepted", "superseded": None}
    f = led.finding("F-001")
    assert f["state"] == "accepted"
    assert f["decided_round"] == 1
    assert f["history"][-1] == {"round": 1, "from": "open", "to": "accepted", "note": "user: fix"}


@pytest.mark.parametrize("by", ["user", "default-skip", "verifier"])
def test_transition_open_to_rejected(led: Ledger, by: str) -> None:
    led.start()
    led.add(_obj([_finding()]))
    led.set("F-001", "rejected", by, note="not worth it")
    f = led.finding("F-001")
    assert (f["state"], f["rejected_by"], f["decided_round"]) == ("rejected", by, 1)
    assert f["history"][-1]["note"] == f"{by}: not worth it"


def test_transition_accepted_to_resolved_on_check(led: Ledger) -> None:
    _accepted_round1(led)
    led.start()
    out = led.add(_obj([], [_check("F-001")]))
    assert out["checks"] == {"F-001": "resolved"}
    assert led.finding("F-001")["state"] == "resolved"


def test_transition_accepted_to_open_on_still_present(led: Ledger) -> None:
    _accepted_round1(led)
    led.start()
    out = led.add(_obj([], [_check("F-001", "STILL-PRESENT")]))
    assert out["checks"] == {"F-001": "reopened"}
    f = led.finding("F-001")
    assert f["state"] == "open"
    assert f["history"][-1]["from"] == "accepted"


def test_transition_accepted_to_open_on_reopens(led: Ledger) -> None:
    _accepted_round1(led)
    led.start()
    out = led.add(_obj([_finding(kind="REOPENS", ref="F-001", where="a.py:9")], [_check("F-001")]))
    assert out["findings"]["C-1"] == {"id": "F-001", "effect": "reopened"}
    f = led.finding("F-001")
    assert f["state"] == "open"
    assert f["where"] == "a.py:9"  # re-targeted to the new report
    reopen = next(h for h in f["history"] if h["round"] == 2 and h["to"] == "open")
    assert reopen["from"] == "accepted"
    assert '"where": "a.py:1"' in reopen["note"]  # previous values kept in history


def test_transition_resolved_to_open_on_reopens(led: Ledger) -> None:
    _accepted_round1(led)
    led.round(_obj([], [_check("F-001")]))
    _commit(led.repo, "a.py", "three\n")
    led.start()
    out = led.add(_obj([_finding(kind="REOPENS", ref="F-001")]))
    assert out["findings"]["C-1"] == {"id": "F-001", "effect": "reopened"}
    assert led.finding("F-001")["state"] == "open"
    assert led.finding("F-001")["history"][-1]["from"] == "resolved"


def test_transition_rejected_by_user_to_open_on_challenge(led: Ledger) -> None:
    led.round(_obj([_finding()]), {"F-001": ("rejected", "user")})
    _commit(led.repo, "a.py", "two\n")
    led.start()
    out = led.add(_obj([_finding(kind="FLIP-FLOP", ref="F-001", severity="should-fix")]))
    assert out["findings"]["C-1"] == {"id": "F-001", "effect": "challenged"}
    f = led.finding("F-001")
    assert (f["state"], f["rejected_by"]) == ("open", None)
    assert f["severity"] == "should-fix"


@pytest.mark.parametrize("prior", ["accepted", "resolved"])
def test_transition_to_superseded_when_flipflop_accepted(led: Ledger, prior: str) -> None:
    _accepted_round1(led)
    checks = [_check("F-001", "RESOLVED")] if prior == "resolved" else [_check("F-001", "STILL-PRESENT")]
    led.start()
    led.add(_obj([_finding(kind="FLIP-FLOP", ref="F-001")], checks))
    if prior == "accepted":
        led.set("F-001", "accepted")
    out = led.set("F-002", "accepted")
    assert out["superseded"] == "F-001"
    f = led.finding("F-001")
    assert f["state"] == "superseded"
    assert f["history"][-1] == {"round": 2, "from": prior, "to": "superseded", "note": "superseded by F-002"}


def test_auto_supersede_is_noop_when_already_superseded(led: Ledger) -> None:
    _accepted_round1(led)
    led.start()
    led.add(
        _obj(
            [_finding("C-1", kind="FLIP-FLOP", ref="F-001"), _finding("C-2", kind="FLIP-FLOP", ref="F-001")],
            [_check("F-001")],
        )
    )
    assert led.set("F-002", "accepted")["superseded"] == "F-001"
    history_len = len(led.finding("F-001")["history"])
    assert led.set("F-003", "accepted")["superseded"] is None
    assert led.finding("F-001")["state"] == "superseded"
    assert len(led.finding("F-001")["history"]) == history_len


# ---------------------------------------------------------------------------
# Forbidden classes
# ---------------------------------------------------------------------------


def test_set_to_state_outside_table_is_rejected(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding()]))
    out = led.fail("set", "--id", "F-001", "--to", "resolved")
    assert out["error"].startswith("usage:")
    assert led.finding("F-001")["state"] == "open"


def test_set_from_non_open_fails(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding()]))
    led.set("F-001", "accepted")
    out = led.fail("set", "--id", "F-001", "--to", "rejected", "--by", "user")
    assert out["id"] == "F-001"


def test_set_rejected_without_by_fails(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding()]))
    assert "--by" in led.fail("set", "--id", "F-001", "--to", "rejected")["error"]


def test_set_accepted_with_by_fails(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding()]))
    assert "--by" in led.fail("set", "--id", "F-001", "--to", "accepted", "--by", "user")["error"]


def test_set_before_add_fails(led: Ledger) -> None:
    led.start()
    led.fail("set", "--id", "F-001", "--to", "accepted")


def test_set_outside_started_round_fails(led: Ledger) -> None:
    led.round(_obj([_finding()]), {"F-001": ("accepted", None)})
    led.fail("set", "--id", "F-001", "--to", "accepted")


def test_set_without_any_round_fails(led: Ledger) -> None:
    """No ledger at all (fix #08 F-061): ``set`` is outside a started round too."""
    assert "start-round" in led.fail("set", "--id", "F-001", "--to", "accepted")["error"]
    assert not led.path.exists()


def test_add_outside_started_round_fails(led: Ledger) -> None:
    out = led.fail("add", stdin=_obj())
    assert "start-round" in out["error"]
    assert not led.path.exists()


def test_second_add_fails(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding()]))
    led.fail("add", stdin=_obj([_finding()]))
    assert len(led.data()["findings"]) == 1


def test_set_unknown_id_fails(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding()]))
    assert led.fail("set", "--id", "F-099", "--to", "accepted")["id"] == "F-099"


# ---------------------------------------------------------------------------
# Validation (both modes) — any failure writes nothing
# ---------------------------------------------------------------------------


def _bad(**overrides: Any) -> dict[str, Any]:
    f = _finding()
    f.update(overrides)
    return f


_VALIDATION_CASES: dict[str, Any] = {
    "not_json": "{nope",
    "top_level_not_object": "[]",
    "missing_top_key": {"mode": "verified", "findings": []},
    "unknown_top_key": {**_obj(), "extra": 1},
    "duplicate_json_key": '{"mode": "verified", "mode": "fallback", "checks": [], "findings": []}',
    "bad_mode": _obj(mode="maybe"),
    "checks_not_list": {"mode": "verified", "checks": {}, "findings": []},
    "findings_not_list": {"mode": "verified", "checks": [], "findings": {}},
    "finding_not_object": _obj(["C-1"]),  # type: ignore[list-item]
    "missing_finding_key": _obj([{k: v for k, v in _finding().items() if k != "title"}]),
    "unknown_finding_key": _obj([{**_finding(), "body": "x"}]),
    "duplicate_finding_key": _obj([_finding("C-1"), _finding("C-1")]),
    "empty_title": _obj([_bad(title=" ")]),
    "bad_severity": _obj([_bad(severity="blocker")]),
    "bad_verdict": _obj([_bad(verdict="MAYBE")]),
    "bad_graded": _obj([_bad(graded="blocker")]),
    "missing_graded": _obj([{k: v for k, v in _finding().items() if k != "graded"}]),
    "severity_action_is_no_longer_an_input": _obj([{**_finding(), "severity_action": "keep"}]),
    "bad_relation_kind": _obj([_bad(relation={"kind": "SAME", "ref": None})]),
    "relation_unknown_key": _obj([_bad(relation={"kind": "NEW", "ref": None, "x": 1})]),
    "ref_missing_for_duplicate": _obj([_bad(relation={"kind": "DUPLICATE", "ref": None})]),
    "evidence_without_verdict": _obj([_bad(verdict=None)]),
    "verdict_without_evidence": _obj([_bad(evidence=None)]),
    "note_not_string": _obj([_bad(note=3)]),
    "promote_unverified": _obj([_bad(severity="nice-to-have", graded="should-fix", verdict=None, evidence=None)]),
    "demoted_blocking_without_verdict": _obj([_bad(graded="nice-to-have", verdict=None, evidence=None)]),
    "verified_blocking_without_verdict": _obj([_bad(verdict=None, evidence=None)]),
    "verified_without_scenario_not_demoted": _obj([_bad(reproduces_when=None)]),
    "must_fix_plausible": _obj([_bad(verdict="PLAUSIBLE")]),
    "must_fix_refuted": _obj([_bad(verdict="REFUTED")]),
    "promote_to_must_fix_plausible": _obj([_bad(severity="should-fix", graded="must-fix", verdict="PLAUSIBLE")]),
    "grave_if_true_not_bool": _obj([{**_finding(), "grave_if_true": "yes"}]),
    "grave_if_true_confirmed": _obj([{**_finding(), "grave_if_true": True}]),
    "needs_user_not_bool": _obj([{**_finding(), "needs_user": "yes"}]),
    "needs_user_refuted": _obj([_bad(verdict="REFUTED", reproduces_when=None, graded="nice-to-have", needs_user=True)]),
    "settled_not_bool": _obj([{**_finding(note="(a) rather than (b)"), "settled": "yes"}]),
    "settled_without_note": _obj([_finding(settled=True)]),
    "dropped_non_empty": {**_obj([_finding()]), "dropped": ["edge-case-hunter: the second finding"]},
    "dropped_not_a_list": {**_obj(), "dropped": "none"},
    "dropped_not_strings": {**_obj(), "dropped": [1]},
    "fallback_with_verdict": _obj([_finding()], mode="fallback"),
    "check_ref_not_accepted": _obj([], [_check("F-001")]),
    "check_ref_not_string": _obj([], [{"ref": ["F-001"], "status": "RESOLVED", "evidence": "a.py:1"}]),
    "check_not_object": _obj([], ["F-001"]),  # type: ignore[list-item]
    "promote_without_scenario": _obj([_bad(severity="nice-to-have", graded="should-fix", reproduces_when=None)]),
    # Fix #02 F-021: a fallback round verifies nothing — no checks, keep, NEW only.
    "fallback_with_checks": _obj([], [_check("F-001")], mode="fallback"),
    "fallback_graded": _obj([{**_unverified(), "graded": "must-fix"}], mode="fallback"),
    "fallback_relation_duplicate": _obj([_unverified(kind="DUPLICATE", ref="F-001")], mode="fallback"),
    # Fix #02 F-022: a refuted finding cannot reopen or flip anything.
    "refuted_reopens": _obj(
        [
            _bad(
                verdict="REFUTED",
                reproduces_when=None,
                graded="nice-to-have",
                relation={"kind": "REOPENS", "ref": "F-001"},
            )
        ]
    ),
    "refuted_flipflop": _obj(
        [
            _bad(
                verdict="REFUTED",
                reproduces_when=None,
                graded="nice-to-have",
                relation={"kind": "FLIP-FLOP", "ref": "F-001"},
            )
        ]
    ),
}


@pytest.mark.parametrize("case", sorted(_VALIDATION_CASES))
def test_add_validation_rejects(led: Ledger, case: str) -> None:
    led.start()
    led.consolidate(_count_of(_VALIDATION_CASES[case]))
    before = led.path.read_text(encoding="utf-8")
    led.fail("add", stdin=_VALIDATION_CASES[case])
    assert led.path.read_text(encoding="utf-8") == before  # nothing written, added still false
    assert led.data()["rounds"][-1]["added"] is False


def test_add_duplicate_json_key_names_the_key(led: Ledger) -> None:
    led.start()
    assert led.fail("add", stdin=_VALIDATION_CASES["duplicate_json_key"])["key"] == "mode"


def test_add_validation_check_errors(led: Ledger) -> None:
    """Check-element rules need an accepted finding to exist first."""
    _accepted_round1(led)
    led.start()
    cases = [
        _obj([], [{"ref": "F-001", "status": "RESOLVED"}]),  # missing key
        _obj([], [_check("F-001", "GONE")]),  # bad enum
        _obj([], [_check("F-001"), _check("F-001")]),  # duplicate ref
        _obj([], [_check("F-001", evidence="")]),  # empty evidence
        _obj([], []),  # verified: checks != accepted set
    ]
    for case in cases:
        led.fail("add", stdin=case)
    assert led.data()["rounds"][-1]["added"] is False
    assert led.fail("add", stdin=_obj([], []))["missing"] == ["F-001"]


@pytest.mark.parametrize(
    "finding",
    [
        {**_finding(severity="should-fix", verdict="PLAUSIBLE"), "grave_if_true": True},
        _finding(reproduces_when=None, source="sph-review-acceptance-auditor"),
        _finding(reproduces_when=None, source="sph-review-regression-proof"),
        _finding(severity="should-fix", reproduces_when=None, source="sph-review-fit-auditor"),
        _finding(reproduces_when=None, graded="nice-to-have"),
        _finding(severity="nice-to-have", verdict=None, evidence=None, reproduces_when=None),
        _finding(severity="nice-to-have", graded="should-fix"),
        _finding(severity="should-fix", graded="must-fix"),
        _finding(severity="nice-to-have", graded="should-fix", verdict="PLAUSIBLE"),
        _finding(verdict="REFUTED", reproduces_when=None, graded="nice-to-have"),
        _finding(needs_user=True),
        _finding(needs_user=False),
    ],
    ids=[
        "grave-if-true",
        "acceptance-exempt",
        "regression-exempt",
        "fit-exempt",
        "demoted",
        "nice-unverified",
        "promoted",
        "promoted-to-must-fix",
        "promoted-plausible",
        "refuted-demoted",
        "needs-user",
        "needs-user-false",
    ],
)
def test_add_validation_accepts_verified(led: Ledger, finding: dict[str, Any]) -> None:
    led.start()
    led.add(_obj([finding]))
    assert led.data()["rounds"][-1]["added"] is True


def test_scenario_exempt_reviewers(mod: ModuleType) -> None:
    """Only the reviewers whose findings are about the story, the PR or a written rule skip the scenario."""
    assert {
        "sph-review-acceptance-auditor",
        "sph-review-regression-proof",
        "sph-review-fit-auditor",
    } == mod.SCENARIO_EXEMPT


def test_add_fallback_accepts_unverified_and_skips_check_cover(led: Ledger) -> None:
    _accepted_round1(led)
    led.start()
    out = led.add(_obj([_unverified()], mode="fallback"))
    assert out == {"findings": {"C-1": {"id": "F-002", "effect": "new"}}, "checks": {}}


@pytest.mark.parametrize(
    ("reported", "graded", "action"),
    [
        ("must-fix", "should-fix", "demote"),
        ("should-fix", "must-fix", "promote"),
        ("must-fix", "nice-to-have", "demote"),
        ("nice-to-have", "should-fix", "promote"),
        ("should-fix", "should-fix", "keep"),
    ],
)
def test_add_graded_is_the_stored_severity(led: Ledger, reported: str, graded: str, action: str) -> None:
    """C-9: the verifier's ``graded`` is final, in both directions; ``severity_action`` is derived."""
    led.start()
    led.add(_obj([_finding(severity=reported, graded=graded)]))
    f = led.finding("F-001")
    assert (f["reported_severity"], f["severity"], f["severity_action"]) == (reported, graded, action)


def test_add_graded_missing_names_the_key(led: Ledger) -> None:
    led.start()
    err = led.fail("add", stdin=_VALIDATION_CASES["missing_graded"])
    assert (err["error"], err["key"]) == ("findings[0]: missing key", "graded")


def test_add_graded_fallback_stores_the_reported_severity(led: Ledger) -> None:
    led.start()
    led.add(_obj([_unverified(severity="should-fix")], mode="fallback"))
    f = led.finding("F-001")
    assert (f["reported_severity"], f["severity"], f["severity_action"]) == ("should-fix", "should-fix", "keep")


@pytest.mark.parametrize(
    ("case", "key"),
    [
        ("must_fix_plausible", "graded"),
        ("must_fix_refuted", "graded"),
        ("verified_without_scenario_not_demoted", "graded"),
        ("grave_if_true_confirmed", "grave_if_true"),
        ("fallback_graded", "graded"),
    ],
)
def test_add_graded_rules_name_the_key(led: Ledger, case: str, key: str) -> None:
    led.start()
    assert led.fail("add", stdin=_VALIDATION_CASES[case])["key"] == key


@pytest.mark.parametrize("needs_user", [True, False, None])
def test_add_needs_user_is_stored_with_a_false_default(led: Ledger, needs_user: bool | None) -> None:
    led.start()
    led.add(_obj([_finding(needs_user=needs_user)]))
    assert led.finding("F-001")["needs_user"] is bool(needs_user)


def test_add_needs_user_on_refuted_is_rejected(led: Ledger) -> None:
    led.start()
    assert led.fail("add", stdin=_VALIDATION_CASES["needs_user_refuted"])["key"] == "needs_user"


def test_add_needs_user_follows_a_reopening(led: Ledger) -> None:
    """``_retarget`` writes the new value and keeps the previous one in the history note."""
    _accepted_round1(led)
    led.start()
    led.add(_obj([_finding(kind="REOPENS", ref="F-001", needs_user=True)], [_check("F-001")]))
    f = led.finding("F-001")
    assert f["needs_user"] is True
    reopen = next(h for h in f["history"] if h["note"].startswith("reopened:"))
    assert '"needs_user": false' in reopen["note"]


@pytest.mark.parametrize("settled", [True, False, None])
def test_add_settled_is_stored_with_a_false_default(led: Ledger, settled: bool | None) -> None:
    """QS-600 AC-4 — the flag of a choice the verifier settled for the user."""
    led.start()
    led.add(_obj([_finding(settled=settled, note="(a) rather than (b)")]))
    assert led.finding("F-001")["settled"] is bool(settled)


@pytest.mark.parametrize("case", ["settled_not_bool", "settled_without_note"])
def test_add_settled_refusals_name_the_key(led: Ledger, case: str) -> None:
    """QS-600 AC-4 — a settled finding always tells the user the choice and its alternative."""
    led.start()
    assert led.fail("add", stdin=_VALIDATION_CASES[case])["key"] == "settled"


@pytest.mark.parametrize("extra", [{"needs_user": True}, {"verdict": "REFUTED", "graded": "nice-to-have"}])
def test_add_accepts_settled_where_it_has_no_effect(led: Ledger, extra: dict[str, Any]) -> None:
    """QS-600 — a stray flag never costs the round: such a finding is not in the settled list."""
    led.start()
    led.add(_obj([{**_finding(settled=True, note="n"), **extra}]))
    assert led.ok("triage")["settled"] == []


# --- QS-619: a breach of a principle -----------------------------------------


_BREACH_TITLES = ("Principle: it writes outside its directory", "[discuss] Principle: it writes outside its directory")
_BREACH_SOURCES = ("sph-review-fit-auditor", "sph-review-correctness-hunter")


def _breach(**kw: Any) -> dict[str, Any]:
    """A breach as the verifier answers it when it is confirmed, with no runtime scenario."""
    return _finding(
        **{"title": _BREACH_TITLES[1], "source": _BREACH_SOURCES[0], "reproduces_when": None, "needs_user": True, **kw}
    )


def _plausible_breach(**kw: Any) -> dict[str, Any]:
    """The same, when reading cannot settle it."""
    return {**_breach(**{"verdict": "PLAUSIBLE", "graded": "should-fix", **kw}), "grave_if_true": True}


@pytest.mark.parametrize("title", _BREACH_TITLES)
@pytest.mark.parametrize("source", _BREACH_SOURCES)
@pytest.mark.parametrize(
    "answer",
    [
        _breach(),
        _breach(severity="should-fix", graded="must-fix"),
        _breach(reproduces_when="a run from another directory"),
        _plausible_breach(),
        _plausible_breach(needs_user=False),
        _breach(verdict="REFUTED", graded="nice-to-have", needs_user=False),
        _breach(verdict="REFUTED", graded="should-fix", needs_user=False),
    ],
    ids=["confirmed", "raised", "with-a-scenario", "plausible", "plausible-no-question", "refuted", "refuted-should"],
)
def test_add_accepts_a_breach_that_reaches_the_user(
    led: Ledger, title: str, source: str, answer: dict[str, Any]
) -> None:
    """QS-619 AC-6: with and without the tag, from both reviewers, and with no scenario whatever the source."""
    led.start()
    led.add(_obj([{**answer, "title": title, "source": source}]))
    assert led.data()["rounds"][-1]["added"] is True


@pytest.mark.parametrize("title", _BREACH_TITLES)
@pytest.mark.parametrize("source", _BREACH_SOURCES)
@pytest.mark.parametrize(
    ("answer", "key"),
    [
        (_breach(graded="should-fix"), "graded"),
        (_breach(graded="nice-to-have"), "graded"),
        (_breach(needs_user=False), "needs_user"),
        (_breach(needs_user=None), "needs_user"),
        ({**_plausible_breach(), "grave_if_true": False}, "grave_if_true"),
        (_breach(verdict="PLAUSIBLE", graded="nice-to-have"), "grave_if_true"),
        (_breach(severity="nice-to-have", verdict=None, evidence=None, needs_user=False), "verdict"),
        (_breach(settled=True, note="kept as it is"), "settled"),
        (_breach(verdict="REFUTED", graded="nice-to-have", needs_user=False, settled=True, note="n"), "settled"),
    ],
    ids=[
        "confirmed-should-fix",
        "confirmed-nice-to-have",
        "confirmed-not-asked",
        "confirmed-question-left-out",
        "plausible-not-grave",
        "plausible-flag-left-out",
        "no-verdict",
        "settled",
        "refuted-settled",
    ],
)
def test_add_refuses_a_breach_that_would_not_reach_the_user(
    led: Ledger, title: str, source: str, answer: dict[str, Any], key: str
) -> None:
    """QS-619 AC-6: the refusal names the key, and nothing is recorded."""
    led.start()
    assert led.fail("add", stdin=_obj([{**answer, "title": title, "source": source}]))["key"] == key
    assert led.data()["rounds"][-1]["added"] is False


@pytest.mark.parametrize("title", ["The Principle: page is stale", "[discuss] Altitude: Principle: x", "Principles: x"])
def test_add_reads_a_breach_at_the_start_of_the_title_only(led: Ledger, title: str) -> None:
    """QS-619 AC-6: any other finding keeps its rules: no scenario is ``nice-to-have``, and no question is forced."""
    led.start()
    finding = _finding(title=title, reproduces_when=None, source=_BREACH_SOURCES[1])
    assert led.fail("add", stdin=_obj([finding]))["key"] == "graded"
    led.add(_obj([_finding(title=title)]))
    assert led.finding("F-001")["needs_user"] is False


def test_add_records_a_breach_of_an_unverified_round(led: Ledger) -> None:
    """QS-619: the table is for a verified round; an unverified one asks about every must-fix."""
    led.start()
    led.add(_obj([_unverified(title=_BREACH_TITLES[0])], mode="fallback"))
    (asked,) = led.ok("triage")["user"]
    assert (asked["bucket"], asked["recommended"]) == ("Unverified", "fix")


@pytest.mark.parametrize("answer", [_breach(), _plausible_breach()], ids=["confirmed", "plausible"])
@pytest.mark.parametrize(("lane", "round_n"), [("product", 1), ("product", 2), ("product", 3), ("factory", 1)])
def test_a_breach_is_asked_at_every_round(
    led: Ledger, mod: ModuleType, answer: dict[str, Any], lane: str, round_n: int
) -> None:
    """QS-619 AC-7: neither fixed nor skipped by default; "fix" comes first."""
    axes = {"kind": "feature", "target": lane, "lane": f"feature-{lane}"}
    led.monkeypatch.setattr(mod, "_task_axes", lambda issue: axes)
    _empty_rounds(led, round_n - 1)
    led.start()
    led.add(_obj([answer]))
    out = led.ok("triage")
    assert out["applied"] == []
    assert [(f["id"], f["title"], f["recommended"]) for f in out["user"]] == [("F-001", _BREACH_TITLES[1], "fix")]


@pytest.mark.parametrize("answer", [_breach, _plausible_breach], ids=["confirmed", "plausible"])
@pytest.mark.parametrize("round_n", [2, 3])
def test_a_breach_the_user_kept_is_asked_with_their_decision_first(
    led: Ledger, answer: Callable[..., dict[str, Any]], round_n: int
) -> None:
    """QS-619: raised again in changed code, "keep it" is listed first."""
    _empty_rounds(led, round_n - 2)
    led.round(_obj([_breach()]), {"F-001": ("rejected", "user")})
    _commit(led.repo, "a.py", "two\n")
    led.start()
    led.add(_obj([answer(kind="FLIP-FLOP", ref="F-001")]))
    (asked,) = led.ok("triage")["user"]
    assert (asked["id"], asked["recommended"]) == ("F-001", "skip")


@pytest.mark.parametrize("round_n", [2, 3])
def test_a_breach_that_a_fix_brought_in_is_asked_with_fix_first(led: Ledger, round_n: int) -> None:
    """QS-619: the user never saw this breach; it is a finding of its own."""
    _empty_rounds(led, round_n - 2)
    _accepted_round1(led)
    led.start()
    led.add(_obj([_breach()], [_check("F-001")]))
    (asked,) = led.ok("triage")["user"]
    assert (asked["id"], asked["recommended"]) == ("F-002", "fix")


def test_a_kept_breach_that_turns_out_worse_is_asked_as_the_same_one(led: Ledger) -> None:
    """QS-619 review F-002: kept when plausible, confirmed later in the same lines: "keep it" comes first."""
    led.round(_obj([_plausible_breach()]), {"F-001": ("rejected", "user")})
    _commit(led.repo, "b.py", "two\n")
    led.start()
    assert led.add(_obj([_breach(kind="DUPLICATE", ref="F-001")]))["findings"]["C-1"] == {
        "id": "F-001",
        "effect": "challenged",
    }
    (asked,) = led.ok("triage")["user"]
    assert (asked["id"], asked["severity"], asked["recommended"]) == ("F-001", "must-fix", "skip")


def test_a_breach_the_user_kept_is_not_asked_twice_in_the_same_lines(led: Ledger) -> None:
    """QS-619: a repeat of a breach that the user answered stays a duplicate."""
    led.round(_obj([_breach()]), {"F-001": ("rejected", "user")})
    _commit(led.repo, "b.py", "two\n")
    led.start()
    led.add(_obj([_breach(kind="DUPLICATE", ref="F-001")]))
    assert led.ok("triage")["user"] == []


@pytest.mark.parametrize("kind", ["DUPLICATE", "REOPENS", "FLIP-FLOP"])
@pytest.mark.parametrize("decision", [("rejected", "user"), ("accepted", None)], ids=["skipped", "fixed"])
@pytest.mark.parametrize("answer", [_breach, _plausible_breach], ids=["confirmed", "plausible"])
def test_add_refuses_a_breach_related_to_another_finding(
    led: Ledger, kind: str, decision: tuple[str, str | None], answer: Callable[..., dict[str, Any]]
) -> None:
    """QS-619 review F-001: the user never answered about the principle, so the breach is ``NEW``."""
    led.round(_obj([_finding()]), {"F-001": decision})
    _commit(led.repo, "a.py", "two\n")
    led.start()
    checks = [_check("F-001")] if decision[0] == "accepted" else []
    assert led.fail("add", stdin=_obj([answer(kind=kind, ref="F-001")], checks))["key"] == "relation"
    led.add(_obj([answer()], checks))
    assert [f["id"] for f in led.ok("triage")["user"]] == ["F-002"]


def test_add_refuses_a_repeat_of_a_breach_the_verifier_had_refuted(led: Ledger) -> None:
    """QS-619 review F-001: the user never saw that one either. A refuted breach may still repeat anything."""
    refuted = _breach(verdict="REFUTED", graded="should-fix", needs_user=False)
    led.start()
    led.add(_obj([refuted]))
    led.ok("triage")
    led.ok("close-round")
    _commit(led.repo, "b.py", "two\n")
    led.start()
    repeat = {"kind": "DUPLICATE", "ref": "F-001"}
    assert led.fail("add", stdin=_obj([_plausible_breach(**repeat)]))["key"] == "relation"
    led.add(_obj([{**refuted, "relation": repeat}]))


@pytest.mark.parametrize(
    "title", ["[discuss]Principle: x", "[Discuss] Principle: x", " Principle: x", "principle: x", "x, retyped"]
)
def test_add_reads_the_title_that_was_consolidated(led: Ledger, title: str) -> None:
    """QS-619 review F-003: a title that the verifier retypes neither turns the guard off nor reaches the ledger."""
    led.start()
    led.consolidates = False
    led.ok("consolidate", stdin=[{**_merged(1)[0], "title": _BREACH_TITLES[1]}])
    retyped = _breach(title=title, graded="should-fix", needs_user=False)
    assert led.fail("add", stdin=_obj([retyped]))["key"] == "graded"
    led.add(_obj([_breach(title=title)]))
    assert led.finding("F-001")["title"] == _BREACH_TITLES[1]


@pytest.mark.parametrize("title", ["[discuss]Principle: x", "[Discuss] Principle: x", " Principle: x", "principle: x"])
def test_add_knows_a_breach_whatever_the_case_and_spacing(led: Ledger, title: str) -> None:
    """QS-619 review F-003: the tag may be retyped by the consolidation too."""
    led.start()
    assert led.fail("add", stdin=_obj([_breach(title=title, needs_user=False)]))["key"] == "needs_user"


_KEEP = "keep it: the principle is knowingly broken here"


def _stop(led: Ledger) -> dict[str, Any]:
    """The second option of the question that ``next-round`` asks, the one that stops the loop."""
    question = led.next()["question"]
    assert "cap --issue" in question["options"][1]["then"]
    return question["options"][1]


def _factory_lane(led: Ledger, mod: ModuleType) -> None:
    axes = {"kind": "feature", "target": "factory", "lane": "feature-factory"}
    led.monkeypatch.setattr(mod, "_task_axes", lambda issue: axes)


def test_a_breach_still_there_at_the_end_is_kept_not_left_for_later(led: Ledger, mod: ModuleType) -> None:
    """QS-619 review F-004: the last review of a factory task; the user's "keep it" is their rejection."""
    _factory_lane(led, mod)
    led.round(_obj([_breach()]), {"F-001": ("accepted", None)})
    _commit(led.repo, "a.py", "two\n")
    led.round(_obj([], [_check("F-001", "STILL-PRESENT")]), {"F-001": ("accepted", None)})
    assert _stop(led)["label"] == _KEEP
    assert led.ok("cap", "--decision", "finish")["kept"] == ["F-001"]
    f = led.finding("F-001")
    assert (f["state"], f["rejected_by"]) == ("rejected", "user")
    assert f["history"][-1]["note"] == f"user: {_KEEP}"
    assert led.ok("followups")["candidates"] == []
    assert led.next()["action"] == "done"


def test_the_end_of_a_product_loop_keeps_the_breach_and_leaves_the_others(led: Ledger) -> None:
    """QS-619 review F-004: each finding still to fix gets its own end, named in the option."""
    _empty_rounds(led, 3)
    led.round(_obj([_breach(), _finding("C-2")]), {"F-001": ("accepted", None), "F-002": ("accepted", None)})
    assert _stop(led)["label"] == "finish: keep F-001, a principle knowingly broken; the others are a follow-up"
    assert led.ok("cap", "--decision", "finish")["kept"] == ["F-001"]
    assert [c["key"] for c in led.ok("followups")["candidates"]] == ["F-002"]


def test_an_unchecked_fix_of_a_breach_at_the_end_of_a_factory_loop(led: Ledger, mod: ModuleType) -> None:
    """QS-619 review F-004: with no verifier in round 2, the option that stops the loop files no issue either."""
    _factory_lane(led, mod)
    led.round(_obj([_breach()]), {"F-001": ("accepted", None)})
    _commit(led.repo, "a.py", "two\n")
    led.start()
    led.ok("consolidate", stdin=[])
    led.ok("add", "--fallback")
    led.ok("close-round")
    assert _stop(led)["label"] == _KEEP
    led.ok("cap", "--decision", "finish")
    assert led.ok("followups")["candidates"] == []


def test_add_settled_follows_a_reopening(led: Ledger) -> None:
    """QS-600 AC-4 — a ledger written before the key reads as ``false``, and the new value is taken."""
    _accepted_round1(led)
    data = led.data()
    del data["findings"][0]["settled"]
    led.write(data)
    led.commit_ledger()
    led.start()
    led.add(_obj([_finding(kind="REOPENS", ref="F-001", settled=True, note="n")], [_check("F-001")]))
    f = led.finding("F-001")
    assert f["settled"] is True
    reopen = next(h for h in f["history"] if h["note"].startswith("reopened:"))
    assert '"settled": false' in reopen["note"]


def test_add_rejects_dropped(led: Ledger) -> None:
    """DEC-21: a consolidation that left a reviewer finding without a key is refused."""
    led.start()
    err = led.fail("add", stdin=_VALIDATION_CASES["dropped_non_empty"])
    assert (err["error"], err["dropped"]) == (
        "consolidation dropped findings",
        ["edge-case-hunter: the second finding"],
    )
    assert "consolidate again" in err["hint"]
    assert led.data()["rounds"][-1]["added"] is False
    led.add({**_obj([_finding()]), "dropped": []})  # an empty list is the normal case


def test_add_stores_mode_and_effects(led: Ledger) -> None:
    """C-8: the round keeps the verify mode and one effect per finding it touched."""
    led.round(
        _obj([_finding("C-1"), _finding("C-2"), _finding("C-3"), _finding("C-4")]),
        {
            "F-001": ("accepted", None),
            "F-002": ("accepted", None),
            "F-003": ("rejected", "user"),
            "F-004": ("rejected", "default-skip"),
        },
    )
    rnd1 = led.data()["rounds"][0]
    assert rnd1["verify_mode"] == "verified"
    assert rnd1["effects"] == {"F-001": "new", "F-002": "new", "F-003": "new", "F-004": "new"}
    _commit(led.repo, "a.py", "two\n")
    led.start()
    led.add(
        _obj(
            [
                _finding("C-1", kind="REOPENS", ref="F-001"),
                _finding("C-2", kind="REOPENS", ref="F-001"),  # merged into the first
                _finding("C-3", kind="FLIP-FLOP", ref="F-003"),
                _finding("C-4", kind="DUPLICATE", ref="F-004"),
                _finding("C-5", kind="FLIP-FLOP", ref="F-002"),
                _finding("C-6"),
            ],
            [_check("F-001"), _check("F-002", "STILL-PRESENT")],
        )
    )
    assert led.data()["rounds"][1]["effects"] == {
        "F-001": "reopened",
        "F-002": "reopened",  # its check; the FLIP-FLOP against it is the new F-005
        "F-003": "challenged",
        "F-004": "duplicate",
        "F-005": "flip-flop",
        "F-006": "new",
    }


def test_add_stores_mode_and_effects_fallback_and_resolved(led: Ledger) -> None:
    _accepted_round1(led)
    led.round(_obj([], [_check("F-001")]))
    assert led.data()["rounds"][1]["effects"] == {"F-001": "resolved"}
    _commit(led.repo, "a.py", "three\n")
    led.start()
    led.add(_obj([_unverified()], mode="fallback"))
    rnd = led.data()["rounds"][2]
    assert (rnd["verify_mode"], rnd["effects"]) == ("fallback", {"F-002": "new"})


# ---------------------------------------------------------------------------
# consolidate, and the round the verifier did not answer (add --fallback)
# ---------------------------------------------------------------------------

INPUT_REL = SAMPLE_NAMES.review_dir(ISSUE)


def _entry(title: str, where: str = "a.py:1", severity: str = "should-fix") -> dict[str, str]:
    return {
        "source": "sph-review-edge-case-hunter",
        "severity": severity,
        "where": where,
        "title": title,
        "body": "why",
    }


def test_consolidate_keys_the_findings_and_writes_the_verifier_input(led: Ledger) -> None:
    """The script keys the merged findings and prepares what the verifier reads — it has no shell."""
    _commit(led.repo, "b.py", "two\n")
    led.start()
    out = led.ok(
        "consolidate", stdin=[_entry("first"), _entry("about the ledger", f"{LEDGER_REL}:3"), _entry("second", "b.py")]
    )
    assert out == {"round": 1, "keys": ["C-1", "C-2"], "invalid": ["about the ledger"], "verifier_input": INPUT_REL}
    folder = led.repo / INPUT_REL
    assert json.loads((folder / "findings.json").read_text()) == [
        {"key": "C-1", **_entry("first")},
        {"key": "C-2", **_entry("second", "b.py")},
    ]
    about = json.loads((folder / "round.json").read_text())
    assert (about["round"], about["mode"], about["head"]) == (1, "full", _head(led.repo))
    assert about["story"] == SAMPLE_NAMES.story_path(ISSUE)
    assert "+two" in (folder / "diff.patch").read_text()
    assert (folder / "pr_body.md").read_text() == led.gh.body
    assert json.loads((folder / "ledger.json").read_text())["rounds"][0]["n"] == 1
    # The folder ignores itself: only the ledger shows in the worktree.
    assert _git(led.repo, "status", "--porcelain", "--untracked-files=all") == f"?? {LEDGER_REL}"
    assert [c["key"] for c in led.data()["rounds"][-1]["consolidated"]] == ["C-1", "C-2"]


def test_consolidate_again_replaces_the_list(led: Ledger) -> None:
    led.start()
    led.ok("consolidate", stdin=[_entry("first")])
    assert led.ok("consolidate", stdin=[_entry("first"), _entry("the dropped one")])["keys"] == ["C-1", "C-2"]
    led.consolidates = False
    out = led.add(_obj([_finding("C-1"), _finding("C-2")]))
    assert set(out["findings"]) == {"C-1", "C-2"}
    assert "consolidated" not in led.data()["rounds"][-1]  # the list lives until the round is recorded


def test_consolidate_delta_round_diff_is_the_change_since_the_last_head(led: Ledger) -> None:
    _accepting_rounds(led, 2)
    _commit(led.repo, "a.py", "three\n")
    assert led.start()["mode"] == "delta"
    led.monkeypatch.setattr(led.mod, "_merge_base", None)  # a delta round's diff does not read the PR's base
    led.consolidate(0)
    patch = (led.repo / INPUT_REL / "diff.patch").read_text()
    assert "+three" in patch and "-fix 1" in patch and "review_ledger" not in patch
    ledger = json.loads((led.repo / INPUT_REL / "ledger.json").read_text())
    assert ledger["findings"][1]["file_changed"] is True  # the view the verifier judges relations from


@pytest.mark.parametrize(
    "stdin",
    ["{nope", {"findings": []}, ["C-1"], [{**_entry("x"), "severity": "blocker"}], [{**_entry("x"), "key": "C-9"}]],
    ids=["not-json", "not-a-list", "not-an-object", "bad-severity", "unknown-key"],
)
def test_consolidate_rejects_a_bad_list_and_writes_nothing(led: Ledger, stdin: Any) -> None:
    led.start()
    before = led.path.read_bytes()
    led.fail("consolidate", stdin=stdin)
    assert led.path.read_bytes() == before and not (led.repo / INPUT_REL).exists()


def test_consolidate_writes_nothing_when_the_pr_cannot_be_read(led: Ledger, mod: ModuleType) -> None:
    def refuse(ctx: Any, *args: str, stdin: str | None = None) -> str:
        raise mod.LedgerError(1, "gh pr view failed", detail="no PR")

    led.start()
    before = led.path.read_bytes()
    led.monkeypatch.setattr(mod, "_gh", refuse)
    assert led.fail("consolidate", stdin=[_entry("x")])["detail"] == "no PR"
    assert led.path.read_bytes() == before


def test_consolidate_needs_a_started_round(led: Ledger) -> None:
    assert "start-round" in led.fail("consolidate", stdin=[])["error"]
    led.round(_obj())
    assert "start-round" in led.fail("consolidate", stdin=[])["error"]


def test_add_fallback_records_every_consolidated_finding_unverified(led: Ledger) -> None:
    """The verifier gave no answer: the script builds the round — nothing verified, nothing checked."""
    _accepted_round1(led)
    led.start()
    led.ok("consolidate", stdin=[_entry("first", severity="must-fix"), _entry("second")])
    out = led.ok("add", "--fallback")
    assert out == {
        "findings": {"C-1": {"id": "F-002", "effect": "new"}, "C-2": {"id": "F-003", "effect": "new"}},
        "checks": {},
    }
    f = led.finding("F-002")
    assert (f["state"], f["verdict"], f["severity"], f["title"], f["note"]) == (
        "open",
        None,
        "must-fix",
        "first",
        "unverified",
    )
    assert led.finding("F-001")["state"] == "accepted"  # not checked this round
    assert led.data()["rounds"][-1]["verify_mode"] == "fallback"
    assert [u["bucket"] for u in led.ok("triage")["user"]] == ["Unverified", "Unverified"]


def test_add_refusal_says_what_to_do_next(led: Ledger) -> None:
    led.start()
    assert "--fallback" in led.fail("add", stdin=_VALIDATION_CASES["must_fix_plausible"])["hint"]


# ---------------------------------------------------------------------------
# Reconciliation (D2 add)
# ---------------------------------------------------------------------------


def test_reconcile_preconditions_use_snapshot(led: Ledger) -> None:
    """A RESOLVED check does not invalidate a REOPENS on the same F-x (snapshot = accepted)."""
    _accepted_round1(led)
    led.start()
    out = led.add(_obj([_finding(kind="REOPENS", ref="F-001")], [_check("F-001", "RESOLVED")]))
    assert out["findings"]["C-1"] == {"id": "F-001", "effect": "reopened"}
    assert out["checks"] == {"F-001": "merged"}
    assert led.finding("F-001")["state"] == "open"


def test_reconcile_precedence_reopens_over_still_present(led: Ledger) -> None:
    _accepted_round1(led)
    led.start()
    out = led.add(_obj([_finding(kind="REOPENS", ref="F-001")], [_check("F-001", "STILL-PRESENT")]))
    assert out["findings"]["C-1"]["effect"] == "reopened"
    assert out["checks"] == {"F-001": "merged"}


def test_reconcile_precedence_still_present_over_resolved_is_one_check(led: Ledger) -> None:
    """One check per F-x: STILL-PRESENT alone wins and transitions once."""
    _accepted_round1(led)
    led.start()
    led.add(_obj([], [_check("F-001", "STILL-PRESENT")]))
    transitions = [h for h in led.finding("F-001")["history"] if h["round"] == 2 and h["from"] != h["to"]]
    assert transitions == [{"round": 2, "from": "accepted", "to": "open", "note": "check STILL-PRESENT: a.py:2"}]


def test_reconcile_precedence_challenge_twice_merges(led: Ledger) -> None:
    led.round(_obj([_finding()]), {"F-001": ("rejected", "user")})
    _commit(led.repo, "a.py", "two\n")
    led.start()
    out = led.add(
        _obj([_finding("C-1", kind="FLIP-FLOP", ref="F-001"), _finding("C-2", kind="FLIP-FLOP", ref="F-001")])
    )
    assert out["findings"] == {
        "C-1": {"id": "F-001", "effect": "challenged"},
        "C-2": {"id": "F-001", "effect": "merged"},
    }
    notes = [h["note"] for h in led.finding("F-001")["history"] if h["round"] == 2]
    assert any(n.startswith("merged:") for n in notes)


def test_reconcile_double_reopens_one_transition_one_merged(led: Ledger) -> None:
    _accepted_round1(led)
    led.start()
    out = led.add(
        _obj(
            [_finding("C-1", kind="REOPENS", ref="F-001"), _finding("C-2", kind="REOPENS", ref="F-001")],
            [_check("F-001", "RESOLVED")],
        )
    )
    assert out["findings"]["C-1"]["effect"] == "reopened"
    assert out["findings"]["C-2"]["effect"] == "merged"
    assert out["checks"]["F-001"] == "merged"


def test_reconcile_duplicate_of_decided_does_not_transition(led: Ledger) -> None:
    led.round(_obj([_finding()]), {"F-001": ("rejected", "default-skip")})
    led.start("--force-full")
    out = led.add(_obj([_finding(kind="DUPLICATE", ref="F-001")]))
    assert out["findings"]["C-1"] == {"id": "F-001", "effect": "duplicate"}
    f = led.finding("F-001")
    assert f["state"] == "rejected"
    assert f["history"][-1]["from"] == f["history"][-1]["to"] == "rejected"


def test_reconcile_duplicate_escalation_downgrades_to_new(led: Ledger) -> None:
    led.round(
        _obj([_finding(severity="nice-to-have", verdict=None, evidence=None)]), {"F-001": ("rejected", "default-skip")}
    )
    led.start("--force-full")
    out = led.add(_obj([_finding(kind="DUPLICATE", ref="F-001", severity="should-fix")]))
    assert out["findings"]["C-1"] == {"id": "F-002", "effect": "new-downgraded"}
    f = led.finding("F-002")
    assert f["relation"] is None
    assert f["history"][-1]["note"] == "relation-invalid: DUPLICATE F-001: severity escalated"


def test_reconcile_duplicate_of_superseded_stays_duplicate(led: Ledger) -> None:
    _scenario_superseded(led)
    led.start()
    out = led.add(_obj([_finding(kind="DUPLICATE", ref="F-001")], [_check("F-002")]))
    assert out["findings"]["C-1"] == {"id": "F-001", "effect": "duplicate"}


def _scenario_superseded(led: Ledger) -> None:
    """F-001 accepted (round 1) → F-002 FLIP-FLOP accepted, F-001 superseded (round 2) → push."""
    _accepted_round1(led)
    led.round(
        _obj([_finding(kind="FLIP-FLOP", ref="F-001", where="a.py:3")], [_check("F-001")]),
        {"F-002": ("accepted", None)},
    )
    assert led.finding("F-001")["state"] == "superseded"
    _commit(led.repo, "a.py", "three\n")


@pytest.mark.parametrize("kind", ["REOPENS", "FLIP-FLOP"])
def test_reconcile_superseded_ref_redirects_to_flipflop(led: Ledger, kind: str) -> None:
    _scenario_superseded(led)
    led.start()
    out = led.add(_obj([_finding(kind=kind, ref="F-001")], [_check("F-002")]))
    assert out["findings"]["C-1"] == {"id": "F-003", "effect": "flip-flop"}
    f = led.finding("F-003")
    assert f["relation"] == {"kind": "FLIP-FLOP", "ref": "F-002"}
    assert "superseded" in f["history"][-1]["note"]


def test_reconcile_superseded_without_live_superseder_downgrades(led: Ledger) -> None:
    data = {
        "version": 1,
        "rounds": [{"n": 1, "head": _head(led.repo), "added": False}],
        "findings": [
            {
                "id": "F-001",
                "round": 1,
                "source": "s",
                "reported_severity": "must-fix",
                "severity_action": "keep",
                "severity": "must-fix",
                "where": "a.py:1",
                "title": "t",
                "note": None,
                "verdict": None,
                "evidence": None,
                "reproduces_when": None,
                "relation": None,
                "state": "superseded",
                "rejected_by": None,
                "decided_round": 1,
                "history": [],
            }
        ],
    }
    led.write(data)  # untracked ledger with a round → a started round
    out = led.add(_obj([_finding(kind="REOPENS", ref="F-001")]))
    assert out["findings"]["C-1"] == {"id": "F-002", "effect": "new-downgraded"}


@pytest.mark.parametrize(
    ("setup", "kind"),
    [
        ("unknown", "REOPENS"),
        ("rejected-user", "REOPENS"),
        ("rejected-default-skip", "FLIP-FLOP"),
        ("rejected-verifier", "FLIP-FLOP"),
        ("open", "DUPLICATE"),
        ("open", "REOPENS"),
        ("open", "FLIP-FLOP"),
    ],
)
def test_reconcile_downgrades_invalid_relation(led: Ledger, setup: str, kind: str) -> None:
    if setup == "open":
        data = {
            "version": 1,
            "rounds": [{"n": 1, "head": _head(led.repo), "added": False}],
            "findings": [
                {
                    "id": "F-001",
                    "round": 1,
                    "source": "s",
                    "reported_severity": "must-fix",
                    "severity_action": "keep",
                    "severity": "must-fix",
                    "where": "a.py:1",
                    "title": "t",
                    "note": None,
                    "verdict": None,
                    "evidence": None,
                    "reproduces_when": None,
                    "relation": None,
                    "state": "open",
                    "rejected_by": None,
                    "decided_round": None,
                    "history": [],
                }
            ],
        }
        led.write(data)
    else:
        if setup != "unknown":
            led.round(_obj([_finding()]), {"F-001": ("rejected", setup.removeprefix("rejected-"))})
        led.start("--force-full")
    ref = "F-099" if setup == "unknown" else "F-001"
    out = led.add(_obj([_finding(kind=kind, ref=ref)]))
    assert out["findings"]["C-1"]["effect"] == "new-downgraded"
    new = led.finding(out["findings"]["C-1"]["id"])
    assert new["relation"] is None
    assert new["history"][-1]["note"].startswith(f"relation-invalid: {kind} {ref}: ")


def test_reconcile_new_ignores_ref(led: Ledger) -> None:
    led.start()
    out = led.add(_obj([_finding(ref="F-123")]))
    assert out["findings"]["C-1"]["effect"] == "new"
    assert led.finding("F-001")["relation"] is None


def test_ids_are_sequential_and_widen_past_999(led: Ledger) -> None:
    data = {
        "version": 1,
        "rounds": [{"n": 1, "head": _head(led.repo), "added": False}],
        "findings": [
            {
                "id": "F-999",
                "round": 1,
                "source": "s",
                "reported_severity": "must-fix",
                "severity_action": "keep",
                "severity": "must-fix",
                "where": "a.py:1",
                "title": "t",
                "note": None,
                "verdict": None,
                "evidence": None,
                "reproduces_when": None,
                "relation": None,
                "state": "rejected",
                "rejected_by": "user",
                "decided_round": 1,
                "history": [],
            }
        ],
    }
    led.write(data)
    out = led.add(_obj([_finding()]))
    assert out["findings"]["C-1"]["id"] == "F-1000"


# ---------------------------------------------------------------------------
# start-round branches
# ---------------------------------------------------------------------------


def test_start_round_first_round_is_full(led: Ledger) -> None:
    out = led.start()
    assert out == {
        "status": "new",
        "discarded": False,
        "round": 1,
        "mode": "full",
        "base": None,
        "head": _head(led.repo),
        "reason": None,
        "roster": [
            "sph-review-edge-case-hunter",
            "sph-review-correctness-hunter",
            "sph-review-fit-auditor",
            "sph-review-acceptance-auditor",
        ],
        "brief": out["brief"],
    }
    assert led.data()["rounds"] == [{"n": 1, "head": _head(led.repo), "added": False, "mode": "full", "flags": []}]


def test_start_round_discards_untracked_ledger(led: Ledger) -> None:
    led.start()  # started, never recorded
    out = led.start()
    assert out["discarded"] is True
    assert out["round"] == 1
    assert led.data()["findings"] == []


def test_start_round_discards_dirty_tracked_ledger(led: Ledger) -> None:
    led.round(_obj([_finding()]), {"F-001": ("accepted", None)})
    committed = led.path.read_text(encoding="utf-8")
    _commit(led.repo, "a.py", "two\n")
    led.start()  # round 2 started, never recorded
    _git(led.repo, "add", "--", LEDGER_REL)  # staged counts as dirty too
    out = led.start()
    assert out["discarded"] is True
    assert out["round"] == 2
    assert json.loads(committed)["findings"] == led.data()["findings"]


def test_start_round_committed_unfinished_fails(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding()]))
    led.commit_ledger()  # committed with F-001 still open
    _commit(led.repo, "a.py", "two\n")
    out = led.fail("start-round")
    assert out["error"] == "round 1 committed unfinished"
    assert out["open"] == ["F-001"]


def test_start_round_no_change_same_head(led: Ledger) -> None:
    led.round(_obj())
    out = led.start()
    assert out == {
        "status": "no-change",
        "discarded": False,
        "round": 1,
        "mode": None,
        "base": None,
        "head": _head(led.repo),
        "reason": None,
        "roster": [],
        "brief": None,
        "hint": out["hint"],
    }
    assert len(led.data()["rounds"]) == 1


def test_start_round_no_change_after_ledger_only_commit(led: Ledger) -> None:
    led.round(_obj())  # the ledger commit itself moved HEAD
    assert led.start()["status"] == "no-change"


def test_start_round_story_only_commit_is_new(led: Ledger) -> None:
    led.round(_obj())
    _commit(led.repo, SAMPLE_NAMES.story_path(ISSUE), "story\n")
    assert led.start()["status"] == "new"


def test_start_round_force_full_on_no_change(led: Ledger) -> None:
    led.round(_obj())
    out = led.start("--force-full")
    assert (out["status"], out["round"], out["mode"], out["reason"]) == ("new", 2, "full", "forced")


def test_start_round_git_diff_error_counts_as_changed(led: Ledger) -> None:
    led.round(_obj())
    data = led.data()
    data["rounds"][-1]["head"] = "0" * 40
    led.write(data)
    led.commit_ledger()
    out = led.start()
    assert (out["status"], out["round"], out["mode"]) == ("new", 2, "full")


def test_start_round_round_two_full_round_three_delta(led: Ledger) -> None:
    led.round(_obj())
    _commit(led.repo, "a.py", "two\n")
    out2 = led.start()
    assert (out2["round"], out2["mode"], out2["base"], out2["reason"]) == (2, "full", None, None)
    head2 = _head(led.repo)
    led.add(_obj())
    led.commit_ledger()
    _commit(led.repo, "a.py", "three\n")
    out3 = led.start()
    assert (out3["round"], out3["mode"], out3["base"], out3["reason"]) == (3, "delta", head2, None)


def _two_rounds(led: Ledger) -> None:
    led.round(_obj())
    _commit(led.repo, "a.py", "two\n")
    led.round(_obj())


def test_start_round_forced_full_in_delta_range(led: Ledger) -> None:
    _two_rounds(led)
    _commit(led.repo, "a.py", "three\n")
    out = led.start("--force-full")
    assert (out["round"], out["mode"], out["base"], out["reason"]) == (3, "full", None, "forced")


def test_start_round_base_not_ancestor_is_full(led: Ledger) -> None:
    _two_rounds(led)
    first = _git(led.repo, "rev-list", "--max-parents=0", "HEAD")
    _git(led.repo, "checkout", "-q", "-b", "side", first)
    side = _commit(led.repo, "b.py", "side\n")
    _git(led.repo, "checkout", "-q", BRANCH)
    data = led.data()
    data["rounds"][-1]["head"] = side
    led.write(data)
    led.commit_ledger()
    _commit(led.repo, "a.py", "three\n")
    out = led.start()
    assert (out["mode"], out["reason"]) == ("full", "base not an ancestor")


def test_start_round_base_unknown_is_full(led: Ledger) -> None:
    _two_rounds(led)
    data = led.data()
    data["rounds"][-1]["head"] = "0" * 40
    led.write(data)
    led.commit_ledger()
    out = led.start()
    assert (out["status"], out["mode"], out["reason"]) == ("new", "full", "base unknown")


def test_start_round_merge_commit_since_base_is_full(led: Ledger) -> None:
    _two_rounds(led)
    _git(led.repo, "checkout", "-q", "-b", "side")
    _commit(led.repo, "b.py", "side\n")
    _git(led.repo, "checkout", "-q", BRANCH)
    _commit(led.repo, "a.py", "three\n")
    _git(led.repo, "merge", "-q", "--no-ff", "-m", "merge side", "side")
    out = led.start()
    assert (out["mode"], out["reason"]) == ("full", "merge commit since base")


# ---------------------------------------------------------------------------
# close-round
# ---------------------------------------------------------------------------


def test_close_round_open_fails(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding(), _finding("C-2")]))
    led.set("F-001", "accepted")
    out = led.fail("close-round")
    assert out["open"] == ["F-002"]


def test_close_round_commits_the_ledger_alone(led: Ledger) -> None:
    assert led.ok("close-round") == {"round": 0, "committed": False}  # no ledger yet: nothing to commit
    led.start()
    led.add(_obj([_finding()]))
    led.set("F-001", "accepted")
    (led.repo / "a.py").write_text("a fix in progress\n", encoding="utf-8")
    assert led.ok("close-round") == {"round": 1, "committed": True}
    assert _git(led.repo, "log", "-1", "--format=%s") == SAMPLE_NAMES.subject(ISSUE, "review round 1")
    assert _git(led.repo, "show", "--name-only", "--format=", "HEAD") == LEDGER_REL
    assert _git(led.repo, "status", "--porcelain") == "M a.py"  # the fix in progress is left alone
    assert led.ok("close-round") == {"round": 1, "committed": False}


# ---------------------------------------------------------------------------
# show
# ---------------------------------------------------------------------------


def test_show_json_whole_ledger(led: Ledger) -> None:
    assert led.ok("show") == {"version": 1, "rounds": [], "findings": []}
    led.round(_obj([_finding()]), {"F-001": ("accepted", None)})
    out = led.ok("show", "--format", "json")
    assert out == led.data()
    assert "file_changed" not in out["findings"][0]


def test_show_md_table(led: Ledger) -> None:
    led.round(_obj([_finding(title="pipe | inside")]), {"F-001": ("rejected", "user")})
    out = led.ok("show", "--format", "md")
    lines = out.strip().splitlines()
    assert lines[0] == "| ID | Round | Source | Sev | Where | Title | State | By | Relation |"
    assert lines[2] == (
        "| F-001 | 1 | sph-review-edge-case-hunter | must-fix | a.py:1 | pipe \\| inside | rejected | user |  |"
    )


def test_show_md_relation_column(led: Ledger) -> None:
    _scenario_superseded(led)
    out = led.ok("show", "--format", "md")
    assert "| FLIP-FLOP F-001 |" in out


def test_show_head_file_changed_true_false_null(led: Ledger) -> None:
    _commit(led.repo, "b.py", "b\n")
    led.round(
        _obj(
            [
                _finding("C-1", where="a.py:1"),
                _finding("C-2", where="b.py:4-9"),
                _finding("C-3", where="a.py and b.py"),
                _finding("C-4", where="missing.py:3"),
            ]
        ),
        {
            "F-001": ("accepted", None),
            "F-002": ("accepted", None),
            "F-003": ("accepted", None),
            "F-004": ("rejected", "user"),
        },
    )
    head = _commit(led.repo, "a.py", "changed\n")
    out = led.ok("show", "--head", head)
    by_id = {f["id"]: f for f in out["findings"]}
    assert by_id["F-001"]["file_changed"] is True
    assert "+changed" in by_id["F-001"]["diff_since_decision"]
    assert (by_id["F-002"]["file_changed"], by_id["F-002"]["diff_since_decision"]) == (False, None)
    assert (by_id["F-003"]["file_changed"], by_id["F-003"]["diff_since_decision"]) == (None, None)
    assert (by_id["F-004"]["file_changed"], by_id["F-004"]["diff_since_decision"]) == (None, None)


def test_show_head_git_error_is_null(led: Ledger) -> None:
    led.round(_obj([_finding()]), {"F-001": ("accepted", None)})
    data = led.data()
    data["rounds"][0]["head"] = "0" * 40
    led.write(data)
    out = led.ok("show", "--head", _head(led.repo))
    assert out["findings"][0]["file_changed"] is None


def test_show_head_skips_undecided(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding()]))
    out = led.ok("show", "--head", _head(led.repo))
    assert "file_changed" not in out["findings"][0]


def test_show_diff_since_decision_is_capped(led: Ledger, mod: ModuleType) -> None:
    led.round(_obj([_finding()]), {"F-001": ("accepted", None)})
    head = _commit(led.repo, "a.py", "".join(f"line {i}\n" for i in range(500)))
    diff = led.ok("show", "--head", head)["findings"][0]["diff_since_decision"]
    lines = diff.splitlines()
    assert len(lines) == mod.DIFF_CAP
    assert lines[-1].startswith("... [truncated: ")


# ---------------------------------------------------------------------------
# Exit codes, root resolution, __main__
# ---------------------------------------------------------------------------


def test_corrupt_ledger_invalid_json_exits_2(led: Ledger) -> None:
    led.path.parent.mkdir(parents=True)
    led.path.write_text("{not json", encoding="utf-8")
    assert "corrupt" in led.fail("show", code=2)["error"]


@pytest.mark.parametrize(
    "data",
    [
        {"rounds": [], "findings": []},
        {"version": 2, "rounds": [], "findings": []},
        [],
        {"version": 1, "rounds": {}, "findings": []},
    ],
)
def test_corrupt_ledger_bad_version_or_shape_exits_2(led: Ledger, data: Any) -> None:
    led.path.parent.mkdir(parents=True)
    led.path.write_text(json.dumps(data), encoding="utf-8")
    led.fail("close-round", code=2)


@pytest.mark.parametrize("argv", [[], ["bogus"], ["show"], ["show", "--issue", "x"]])
def test_argparse_errors_exit_1_with_json(mod: ModuleType, argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert mod.main(argv) == 1
    assert json.loads(capsys.readouterr().out)["error"].startswith("usage:")


def test_not_a_repo_exits_1(mod: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    assert mod.main(["show", "--issue", "1", "--root", str(plain)]) == 1
    assert json.loads(capsys.readouterr().out)["error"] == "not a git repo"


def test_root_defaults_to_cwd_repo_and_is_normalised(
    mod: ModuleType, _repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sub = _repo / "docs"
    sub.mkdir()
    monkeypatch.chdir(sub)
    monkeypatch.setattr(mod, "_sync", lambda ctx: _head(_repo))
    monkeypatch.setattr(mod, "_merge_base", lambda ctx, head: head)
    assert mod.main(["start-round", "--issue", str(ISSUE), "--no-bug-product"]) == 0
    assert (_repo / LEDGER_REL).exists()
    capsys.readouterr()
    assert mod.main(["show", "--issue", str(ISSUE), "--root", str(sub)]) == 0
    assert json.loads(capsys.readouterr().out)["rounds"][0]["n"] == 1


def test_script_main_entry(_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert SCRIPT_PATH.is_file()
    monkeypatch.setattr("sys.argv", [str(SCRIPT_PATH), "close-round", "--issue", str(ISSUE), "--root", str(_repo)])
    with pytest.raises(SystemExit) as excinfo:
        runpy.run_path(str(SCRIPT_PATH), run_name="__main__")
    assert excinfo.value.code == 0


# ---------------------------------------------------------------------------
# End-to-end scenarios (AC-3)
# ---------------------------------------------------------------------------


def test_scenario_1_accept_then_resolved_plus_a_repeat(led: Ledger) -> None:
    _accepted_round1(led)
    out = led.round(
        _obj(
            [_finding(source="sph-review-correctness-hunter", kind="DUPLICATE", ref="F-001")],
            [_check("F-001", "RESOLVED")],
        )
    )
    assert out == {"findings": {"C-1": {"id": "F-001", "effect": "duplicate"}}, "checks": {"F-001": "resolved"}}
    assert led.finding("F-001")["state"] == "resolved"
    assert len(led.data()["findings"]) == 1


def test_scenario_2_still_present_and_reopens_repeat_one_transition(led: Ledger) -> None:
    _accepted_round1(led)
    led.start()
    out = led.add(_obj([_finding(kind="REOPENS", ref="F-001")], [_check("F-001", "STILL-PRESENT")]))
    assert out == {"findings": {"C-1": {"id": "F-001", "effect": "reopened"}}, "checks": {"F-001": "merged"}}
    round2 = [h for h in led.finding("F-001")["history"] if h["round"] == 2]
    assert [h for h in round2 if h["from"] != h["to"]] == [round2[0]]
    assert round2[0]["to"] == "open"
    assert sum(h["note"].startswith("merged:") for h in round2) == 1
    led.set("F-001", "accepted")
    led.ok("close-round")


def test_scenario_3_user_reject_challenged_vs_default_skip_new(led: Ledger) -> None:
    led.round(
        _obj([_finding("C-1"), _finding("C-2", severity="nice-to-have", verdict=None, evidence=None)]),
        {"F-001": ("rejected", "user"), "F-002": ("rejected", "default-skip")},
    )
    head = _commit(led.repo, "a.py", "changed\n")
    shown = {f["id"]: f for f in led.ok("show", "--head", head)["findings"]}
    assert shown["F-001"]["file_changed"] is True and shown["F-002"]["file_changed"] is True
    led.start()
    out = led.add(
        _obj(
            [
                _finding("C-1", kind="FLIP-FLOP", ref="F-001"),
                _finding("C-2", severity="nice-to-have", verdict=None, evidence=None),  # verifier: NEW (region changed)
                _finding("C-3", severity="nice-to-have", verdict=None, evidence=None, kind="FLIP-FLOP", ref="F-002"),
            ]
        )
    )
    assert out["findings"] == {
        "C-1": {"id": "F-001", "effect": "challenged"},
        "C-2": {"id": "F-003", "effect": "new"},
        "C-3": {"id": "F-004", "effect": "new-downgraded"},
    }
    assert led.finding("F-002")["state"] == "rejected"


def test_scenario_4_crash_after_add_is_finished_by_triage_not_redone(led: Ledger) -> None:
    """QS-455 review fix F-019: a recorded round is never thrown away. A crash after ``add``
    resumes at ``triage`` (next-round rule 4), and the code pushed meanwhile gets its own round."""
    led.start()
    led.add(_obj([_finding()]))  # crash: never decided nor committed
    _commit(led.repo, "a.py", "pushed\n")
    assert led.next()["action"] == "triage"
    err = led.fail("start-round")
    assert err["error"] == "round 1 is recorded but not committed"
    assert led.ok("triage")["applied"] == [{"id": "F-001", "bucket": "Blocking", "to": "accepted", "by": "auto"}]
    led.ok("close-round")
    led.commit_ledger()
    assert [f["id"] for f in led.data()["findings"]] == ["F-001"]
    assert led.next()["action"] == "review"  # the push is this round's fix as far as the ledger can tell
    assert led.start()["round"] == 2


def test_scenario_5_fallback_round_then_verified_checks_it(led: Ledger) -> None:
    _accepted_round1(led)
    led.start()
    led.add(_obj([_unverified()], mode="fallback"))
    led.set("F-002", "accepted")
    led.ok("close-round")
    led.commit_ledger()
    _commit(led.repo, "a.py", "three\n")
    led.start()
    led.fail("add", stdin=_obj([], [_check("F-002")]))  # F-001 must be checked too
    out = led.add(_obj([], [_check("F-001"), _check("F-002", "STILL-PRESENT")]))
    assert out["checks"] == {"F-001": "resolved", "F-002": "reopened"}


def test_scenario_6_flipflop_accept_supersedes_and_repost_redirects(led: Ledger) -> None:
    _scenario_superseded(led)
    assert led.finding("F-001")["history"][-1]["note"] == "superseded by F-002"
    out = led.round(_obj([_finding(kind="REOPENS", ref="F-001")], [_check("F-002")]), {"F-003": ("rejected", "user")})
    assert out["findings"]["C-1"] == {"id": "F-003", "effect": "flip-flop"}
    assert out["checks"] == {"F-002": "resolved"}
    assert led.finding("F-003")["relation"] == {"kind": "FLIP-FLOP", "ref": "F-002"}


# ---------------------------------------------------------------------------
# Review fix #01 (QS-453 round 1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", ["undo-first", "fix-first"])
def test_fix01_f001_accepting_flipflop_supersedes_open_ref_in_either_order(led: Ledger, order: str) -> None:
    """F-001: "fix A" and "undo A" can never both end up accepted."""
    _accepted_round1(led)
    led.start()
    led.add(_obj([_finding(kind="FLIP-FLOP", ref="F-001")], [_check("F-001", "STILL-PRESENT")]))
    assert led.finding("F-001")["state"] == "open"
    if order == "undo-first":
        assert led.set("F-002", "accepted")["superseded"] == "F-001"
        assert led.finding("F-001")["history"][-1]["from"] == "open"
        led.fail("set", "--id", "F-001", "--to", "accepted")  # no longer decidable
    else:
        led.set("F-001", "accepted")
        assert led.set("F-002", "accepted")["superseded"] == "F-001"
    assert led.finding("F-001")["state"] == "superseded"
    led.ok("close-round")


def test_fix01_f002_redirect_follows_supersede_chain(led: Ledger) -> None:
    """F-002: fix A → undo A → redo A; a re-raise of A targets the live head of the chain."""
    _scenario_superseded(led)  # F-002 supersedes F-001
    led.round(
        _obj([_finding(kind="FLIP-FLOP", ref="F-002", where="a.py:4")], [_check("F-002")]),
        {"F-003": ("accepted", None)},
    )
    assert led.finding("F-002")["state"] == "superseded"
    _commit(led.repo, "a.py", "four\n")
    led.start()
    out = led.add(_obj([_finding(kind="REOPENS", ref="F-001")], [_check("F-003")]))
    assert out["findings"]["C-1"] == {"id": "F-004", "effect": "flip-flop"}
    assert led.finding("F-004")["relation"] == {"kind": "FLIP-FLOP", "ref": "F-003"}


def test_fix01_f002_chain_cycle_without_live_head_downgrades(led: Ledger) -> None:
    head = _head(led.repo)
    base = {
        "round": 1,
        "source": "s",
        "reported_severity": "must-fix",
        "severity_action": "keep",
        "severity": "must-fix",
        "where": "a.py:1",
        "title": "t",
        "note": None,
        "verdict": None,
        "evidence": None,
        "reproduces_when": None,
        "state": "superseded",
        "rejected_by": None,
        "decided_round": 1,
        "history": [],
    }
    led.write(
        {
            "version": 1,
            "rounds": [{"n": 1, "head": head, "added": False}],
            "findings": [
                {**base, "id": "F-001", "relation": {"kind": "FLIP-FLOP", "ref": "F-002"}},
                {**base, "id": "F-002", "relation": {"kind": "FLIP-FLOP", "ref": "F-001"}},
            ],
        }
    )
    out = led.add(_obj([_finding(kind="REOPENS", ref="F-001")]))
    assert out["findings"]["C-1"]["effect"] == "new-downgraded"


def test_fix01_f003_set_recovers_committed_unfinished_round(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding(), _finding("C-2")]))
    led.set("F-001", "accepted")
    led.commit_ledger()  # committed outside the protocol: F-002 still open
    _commit(led.repo, "a.py", "two\n")
    err = led.fail("start-round")
    assert err["open"] == ["F-002"]
    assert "next-round" in err["hint"]
    led.fail("add", stdin=_obj())  # still no second add
    led.set("F-002", "rejected", "user")
    led.ok("close-round")
    led.commit_ledger()
    assert led.start()["round"] == 2


def test_fix01_f003_set_on_clean_finished_ledger_still_fails(led: Ledger) -> None:
    led.round(_obj([_finding()]), {"F-001": ("accepted", None)})
    led.fail("set", "--id", "F-001", "--to", "accepted")


@pytest.mark.parametrize("tracked", [True, False])
def test_fix01_f004_discard_failure_exits_1(led: Ledger, tracked: bool) -> None:
    if tracked:
        led.round(_obj())
        _commit(led.repo, "a.py", "two\n")
    led.start()
    lock = led.repo / ".git" / "index.lock"
    lock.write_text("")
    try:
        err = led.fail("start-round")
    finally:
        lock.unlink()
    assert err["error"] == "could not discard the unfinished round"
    assert led.data()["rounds"][-1]["added"] is False  # untouched


def test_fix01_f005_demoted_repeat_of_demoted_finding_stays_duplicate(led: Ledger) -> None:
    led.round(_obj([_finding(reproduces_when=None, graded="nice-to-have")]), {"F-001": ("rejected", "verifier")})
    led.start("--force-full")
    out = led.add(_obj([_finding(reproduces_when=None, graded="nice-to-have", kind="DUPLICATE", ref="F-001")]))
    assert out["findings"]["C-1"] == {"id": "F-001", "effect": "duplicate"}


@pytest.mark.parametrize("inject", [False, True])
def test_fix01_f008_show_unknown_head_exits_1(led: Ledger, tmp_path: Path, inject: bool) -> None:
    led.round(_obj([_finding()]), {"F-001": ("accepted", None)})
    target = tmp_path / "injected"
    head = f"--output={target}" if inject else "deadbeef"
    assert led.fail("show", f"--head={head}")["head"] == head
    assert not target.exists()  # never reaches git diff as an option


# ---------------------------------------------------------------------------
# Review fix #02 (QS-453 round 2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("consolidated", "missing", "extra"), [(2, ["C-2"], []), (0, [], ["C-1"])])
def test_add_rejects_an_object_that_drops_or_invents_a_finding(
    led: Ledger, consolidated: int, missing: list[str], extra: list[str]
) -> None:
    led.start()
    led.consolidate(consolidated)
    err = led.fail("add", stdin=_obj([_finding("C-1")]))
    assert (err["missing"], err["extra"]) == (missing, extra)
    assert led.data()["rounds"][-1]["added"] is False


def test_add_needs_a_consolidated_round(led: Ledger) -> None:
    led.start()
    led.consolidates = False
    assert "consolidate" in led.fail("add", stdin=_obj())["error"]


def test_add_accepts_the_consolidated_keys_in_any_order(led: Ledger) -> None:
    led.start()
    out = led.add(_obj([_finding("C-2"), _finding("C-1")]))
    assert set(out["findings"]) == {"C-1", "C-2"}


def test_fix02_f029_start_round_keeps_uncommitted_recovery_decisions(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding(), _finding("C-2")]))
    led.commit_ledger()  # committed unfinished: F-001 and F-002 open
    led.set("F-001", "accepted")  # recovery decision, not committed yet
    err = led.fail("start-round")
    assert err["open"] == ["F-002"]
    assert err["discarded"] is False
    assert led.finding("F-001")["state"] == "accepted"  # kept


def test_fix02_f030_check_round_fails_before_add(led: Ledger) -> None:
    led.start()
    err = led.fail("close-round")
    assert "add" in err["error"]


# ---------------------------------------------------------------------------
# Review fix #03 (QS-453 round 3)
# ---------------------------------------------------------------------------


def test_fix03_f033_duplicate_finding_key_reaches_validate(led: Ledger) -> None:
    led.start()
    err = led.fail("add", stdin=_VALIDATION_CASES["duplicate_finding_key"])
    assert err["error"] == "findings[1]: duplicate finding key"


def test_fix03_f032_empty_keys_records_a_checks_only_round(led: Ledger) -> None:
    _accepted_round1(led)
    led.start()
    out = led.add(_obj([], [_check("F-001")]))
    assert out == {"findings": {}, "checks": {"F-001": "resolved"}}


def _committed_unfinished(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding(), _finding("C-2")]))
    led.commit_ledger()  # committed with F-001 and F-002 open


@pytest.mark.parametrize("working", ["deleted", "no-rounds", "corrupt"])
def test_fix03_f035_f036_unusable_working_copy_is_restored_not_kept(led: Ledger, working: str) -> None:
    _committed_unfinished(led)
    if working == "deleted":
        led.path.unlink()
    elif working == "no-rounds":
        led.write({"version": 1, "rounds": [], "findings": []})
    else:
        led.path.write_text("{truncated", encoding="utf-8")
    err = led.fail("start-round")
    assert err["error"] == "round 1 committed unfinished"  # the committed state, restored
    assert err["discarded"] is True
    assert err["open"] == ["F-001", "F-002"]


# ---------------------------------------------------------------------------
# Review fix #04 (QS-453 round 4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("recovering", [False, True])
def test_fix04_f043_committed_unfinished_error_carries_round(led: Ledger, recovering: bool) -> None:
    _committed_unfinished(led)
    if recovering:
        led.set("F-001", "accepted")  # uncommitted recovery decision
    else:
        _commit(led.repo, "a.py", "two\n")
    assert led.fail("start-round")["round"] == 1


# ---------------------------------------------------------------------------
# Review fix #06 (QS-453 round 6)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("new_code", [False, True])
@pytest.mark.parametrize("recovering", [False, True])
def test_fix06_f050_committed_unfinished_reports_changed_since_round(
    led: Ledger, new_code: bool, recovering: bool
) -> None:
    _committed_unfinished(led)
    if new_code:
        _commit(led.repo, "a.py", "new code\n")
    if recovering:
        led.set("F-001", "accepted")
    err = led.fail("start-round")
    assert err["changed_since_round"] is new_code
    assert "start-round again" not in err["hint"]


# ---------------------------------------------------------------------------
# Review fix #08 (QS-453 round 8)
# ---------------------------------------------------------------------------


def test_fix08_f059_recovery_hint_points_to_next_round_without_restating_routing(mod: ModuleType) -> None:
    hint = mod._RECOVERY_HINT
    assert "next-round" in hint
    for rule in ("finish-task", "restart", "start-round again", "fix plan", "triage"):  # routing lives in next-round
        assert rule not in hint, rule


# ---------------------------------------------------------------------------
# start-round: the roster
# ---------------------------------------------------------------------------

_EDGE, _ACCEPT = "sph-review-edge-case-hunter", "sph-review-acceptance-auditor"
_REGRESSION = "sph-review-regression-proof"
_CORRECT, _FIT = "sph-review-correctness-hunter", "sph-review-fit-auditor"


@pytest.mark.parametrize("bug", [False, True])
def test_start_round_roster_follows_the_lane(led: Ledger, mod: ModuleType, bug: bool) -> None:
    """The reviewers of a full and of a delta round come from the issue's lane — no flag."""
    lane = "bug-product" if bug else "feature-product"
    led.monkeypatch.setattr(mod, "_task_axes", lambda issue: {"kind": "x", "target": "product", "lane": lane})
    last = _REGRESSION if bug else _ACCEPT
    first = [_EDGE, _CORRECT, _FIT, last]
    second = [_EDGE, _CORRECT, last]  # the fit auditor runs in round 1 only
    delta = [_EDGE, _CORRECT]
    for text, mode, roster in (("one", "full", first), ("two", "full", second), ("three", "delta", delta)):
        _commit(led.repo, "a.py", f"{text}, again\n")
        out = led.start()
        assert (out["mode"], out["roster"]) == (mode, roster)
        led.add(_obj())
        led.commit_ledger()


@pytest.mark.parametrize("bug", [False, True])
def test_roster_table(mod: ModuleType, bug: bool) -> None:
    """QS-572 AC-1 — the roster of every (lane column, mode, round)."""
    last = _REGRESSION if bug else _ACCEPT
    for n in (1, 2, 3, 6):
        assert mod._roster(bug, "full", n) == ([_EDGE, _CORRECT, _FIT, last] if n == 1 else [_EDGE, _CORRECT, last])
        assert mod._roster(bug, "delta", n) == [_EDGE, _CORRECT]
        assert mod._roster(bug, "check", n) == []  # a check round has no reviewer
    rosters = [mod._roster(bug, mode, n) for mode in ("full", "delta", "check") for n in (1, 2, 3)]
    assert {name for roster in rosters for name in roster} == {_EDGE, _CORRECT, _FIT, last}


@pytest.mark.parametrize(
    ("flag", "full"),
    [
        ("--bug-product", [_EDGE, _CORRECT, _FIT, _REGRESSION]),
        ("--no-bug-product", [_EDGE, _CORRECT, _FIT, _ACCEPT]),
    ],
)
def test_start_round_roster_flag_overrides_the_lane(led: Ledger, mod: ModuleType, flag: str, full: list[str]) -> None:
    def unread(issue: int) -> dict[str, str]:
        raise AssertionError("the labels are not read when the roster is chosen by hand")

    led.monkeypatch.setattr(mod, "_task_axes", unread)
    assert led.start(flag)["roster"] == full
    assert "lane" not in led.data()  # QS-572 D13: no lane recorded, the product rules apply


@pytest.mark.parametrize("labels", [None, ["kind:bug"], ["kind:bug", "kind:feature", "target:product"]])
def test_start_round_fails_when_the_lane_cannot_be_read(led: Ledger, mod: ModuleType, labels: list[str] | None) -> None:
    """Unreadable labels, or labels that declare no lane, never fall back to a default roster."""

    def read_links(issue: int) -> dict[str, Any]:
        if labels is None:
            raise mod.issue_links.LinkError("gh api graphql exited 1")
        return {"labels": labels}

    led.monkeypatch.setattr(mod, "_task_axes", led.real["_task_axes"])
    led.monkeypatch.setattr(mod.issue_links, "read_links", read_links)
    err = led.fail("start-round")
    assert "label" in err["error"]
    assert not led.path.exists()  # no round was opened


def test_task_axes_reads_the_lane_from_the_labels(mod: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mod.issue_links, "read_links", lambda issue: {"labels": ["kind:bug", "target:product", "x"]})
    assert mod._task_axes(7) == {"kind": "bug", "target": "product", "lane": "bug-product"}


def _whole_pr(merge_base: str, head: str) -> str:
    """The brief's command for the diff of the whole PR."""
    return f"`git diff --irreversible-delete {merge_base}..{head} -- . ':(exclude){LEDGER_REL}'`"


def test_start_round_brief_names_the_diff_and_the_explained_files(led: Ledger) -> None:
    """One brief for every reviewer: the PR diff in a full round, the change since the last head in a delta one."""
    first = _head(led.repo)
    brief = led.start("--bug-product")["brief"]
    assert f"Diff to review: {_whole_pr(first, first)}" in brief and SAMPLE_NAMES.story_path(ISSUE) in brief
    assert f"`git show {first}:<path>`" in brief
    led.add(_obj())
    led.commit_ledger()
    _commit(led.repo, "b.py", "a review fix\n")
    led.round(_obj(), None, "--bug-product")
    base = led.data()["rounds"][-1]["head"]
    head = _commit(led.repo, "c.py", "another\n")
    out = led.start("--no-bug-product")
    assert out["mode"] == "delta" and f"`git diff {base}..{head} -- . ':(exclude){LEDGER_REL}'`" in out["brief"]
    assert f"Diff of the whole PR: {_whole_pr(first, head)}" in out["brief"]
    assert "Explained files" not in out["brief"]  # only the regression-proof reviewer uses them
    led.add(_obj())
    led.commit_ledger()
    full = led.start("--bug-product", "--force-full")
    assert f"Explained files (changed by review fixes): b.py, c.py, {LEDGER_REL}" in full["brief"]
    assert first != head


# ---------------------------------------------------------------------------
# start-round: the sync with origin
# ---------------------------------------------------------------------------


@pytest.fixture
def synced(led: Ledger, mod: ModuleType, tmp_path: Path) -> Ledger:
    """``led`` with the real ``_sync``, on a branch pushed to a bare ``origin``."""
    origin = tmp_path / "origin.git"
    _git(tmp_path, "init", "-q", "--bare", str(origin))
    _git(led.repo, "remote", "add", "origin", str(origin))
    _git(led.repo, "push", "-q", "origin", BRANCH)
    led.monkeypatch.setattr(mod, "_sync", led.real["_sync"])
    return led


def _origin_head(led: Ledger) -> str:
    return _git(led.repo, "ls-remote", "origin", f"refs/heads/{BRANCH}").split()[0]


def test_start_round_pushes_a_local_branch_that_is_ahead(synced: Ledger) -> None:
    head = _commit(synced.repo, "a.py", "a fix\n")
    assert _origin_head(synced) != head
    assert synced.ok("start-round")["head"] == head
    assert _origin_head(synced) == head


def test_start_round_refuses_a_local_branch_that_is_behind_or_diverged(synced: Ledger) -> None:
    first = _head(synced.repo)
    _commit(synced.repo, "a.py", "pushed from elsewhere\n")
    _git(synced.repo, "push", "-q", "origin", BRANCH)
    _git(synced.repo, "reset", "-q", "--hard", first)
    assert "behind" in synced.fail("start-round")["error"]
    _commit(synced.repo, "b.py", "local only\n")
    assert "diverged" in synced.fail("start-round")["error"]
    assert not synced.path.exists()


def test_start_round_refuses_uncommitted_work_but_not_the_ledger(synced: Ledger) -> None:
    """Reviewers read the worktree: it must be the commit under review. A dirty ledger is a round to redo."""
    (synced.repo / "a.py").write_text("not committed\n", encoding="utf-8")
    err = synced.fail("start-round")
    assert err["files"] == ["a.py"] and err["hint"]
    _git(synced.repo, "checkout", "--", "a.py")
    synced.ok("start-round")
    assert synced.ok("start-round")["discarded"] is True


# ---------------------------------------------------------------------------
# The diff of the whole PR (QS-608 AC-1): read from git, so GitHub's limit of lines does not stop the review
# ---------------------------------------------------------------------------

OLD = "the old content\n"


@pytest.fixture
def based(synced: Ledger, mod: ModuleType) -> Ledger:
    """``synced`` with the PR's base on origin, which moved on after the branch left it; the branch deletes a file."""
    _commit(synced.repo, "old.py", OLD)
    fork = _head(synced.repo)
    _git(synced.repo, "checkout", "-q", "-b", SAMPLE_BASE)
    _commit(synced.repo, "elsewhere.py", "not of this PR\n")
    _git(synced.repo, "push", "-q", "origin", SAMPLE_BASE)
    _git(synced.repo, "checkout", "-q", BRANCH)
    _git(synced.repo, "branch", "-q", "-D", SAMPLE_BASE)
    _git(synced.repo, "update-ref", "-d", f"refs/remotes/origin/{SAMPLE_BASE}")
    _git(synced.repo, "rm", "-q", "old.py")
    _git(synced.repo, "commit", "-q", "-m", "delete old.py")
    _commit(synced.repo, "b.py", "two\n")
    synced.monkeypatch.setattr(mod, "_merge_base", synced.real["_merge_base"])
    synced.fork = fork
    return synced


def _input(led: Ledger, name: str) -> Path:
    return led.repo / INPUT_REL / name


def test_a_full_round_reads_the_diff_of_the_whole_pr_from_git(based: Ledger) -> None:
    """The fake refuses ``gh pr diff``. A deleted file shows by its name alone; the base's own commits do not show."""
    out = based.start()
    assert (out["mode"], out["base"]) == ("full", None)
    assert f"Diff to review: {_whole_pr(based.fork, out['head'])}" in out["brief"]
    assert f"`git show {based.fork}:<path>`" in out["brief"]
    based.consolidate(0)
    patch = _input(based, "diff.patch").read_text()
    command = out["brief"].partition("Diff to review: `")[2].partition("`")[0]
    printed = subprocess.run(command, shell=True, cwd=based.repo, capture_output=True, text=True, check=True).stdout
    assert patch == printed
    assert "+two" in patch and "deleted file mode" in patch and "old.py" in patch
    assert OLD not in patch and "elsewhere.py" not in patch


def test_the_whole_pr_diff_leaves_the_ledger_out(based: Ledger) -> None:
    based.round(_obj())
    _commit(based.repo, "b.py", "three\n")
    based.start()
    based.consolidate(0)
    patch = _input(based, "diff.patch").read_text()
    assert "+three" in patch and LEDGER_REL not in patch


def test_a_base_that_moves_during_the_round_changes_nothing(based: Ledger) -> None:
    based.start()
    based.consolidate(0)
    before = _input(based, "diff.patch").read_text()
    tree = _git(based.repo, "rev-parse", "HEAD^{tree}")
    tip = _git(based.repo, "ls-remote", "origin", f"refs/heads/{SAMPLE_BASE}").split()[0]
    moved = _git(based.repo, "commit-tree", tree, "-p", tip, "-m", "the base moves")
    _git(based.repo, "push", "-q", "origin", f"{moved}:refs/heads/{SAMPLE_BASE}")
    based.consolidate(0)
    assert _input(based, "diff.patch").read_text() == before


def test_the_verifier_gets_the_old_content_of_the_deleted_files(based: Ledger) -> None:
    based.start()
    based.consolidate(0)
    deleted = _input(based, "deleted.patch").read_text()
    assert f"-{OLD}" in deleted and "b.py" not in deleted


def test_no_deleted_patch_is_left_when_the_round_deletes_nothing(based: Ledger) -> None:
    """The one of an earlier round goes: in a full round that deletes nothing, and in a delta round."""
    based.start()
    based.consolidate(0)
    based.add(_obj())
    based.commit_ledger()
    _commit(based.repo, "old.py", OLD)
    assert based.start()["mode"] == "full"
    assert _input(based, "deleted.patch").exists()
    based.consolidate(0)
    assert not _input(based, "deleted.patch").exists()
    based.add(_obj())
    based.commit_ledger()
    _input(based, "deleted.patch").write_text("an earlier round's\n")
    _git(based.repo, "rm", "-q", "b.py")
    _git(based.repo, "commit", "-q", "-m", "delete b.py")
    assert based.start()["mode"] == "delta"
    based.consolidate(0)
    assert not _input(based, "deleted.patch").exists()
    assert "-two" in _input(based, "diff.patch").read_text()  # a delta keeps the content of what it deletes


def test_a_delta_round_gives_the_diff_of_the_whole_pr_too(based: Ledger) -> None:
    _empty_rounds(based, 2)
    out = based.start()
    assert out["mode"] == "delta"
    assert f"Diff to review: `git diff {out['base']}..{out['head']} -- . " in out["brief"]
    assert f"Diff of the whole PR: {_whole_pr(based.fork, out['head'])}" in out["brief"]
    assert f"`git show {based.fork}:<path>`" in out["brief"]


def _no_base(led: Ledger) -> None:
    _git(led.repo, "push", "-q", "origin", "--delete", SAMPLE_BASE)


def test_start_round_writes_no_round_when_the_base_cannot_be_fetched(based: Ledger) -> None:
    _no_base(based)
    err = based.fail("start-round")
    assert SAMPLE_BASE in err["error"] and err["detail"]
    assert not based.path.exists()


def test_a_delta_round_is_not_opened_either_when_the_base_cannot_be_fetched(based: Ledger) -> None:
    _empty_rounds(based, 2)
    _no_base(based)
    assert SAMPLE_BASE in based.fail("start-round")["error"]
    assert len(based.data()["rounds"]) == 2


@pytest.mark.parametrize("first", [True, False], ids=["round-1", "round-2"])
def test_an_interrupted_round_is_kept_when_the_base_cannot_be_fetched(based: Ledger, first: bool) -> None:
    """Review F-001: the round the user asked for is still there, with its flags, for the next try."""
    if not first:
        based.round(_obj())
    n = based.start("--force-full")["round"]
    before = based.path.read_bytes()
    _git(based.repo, "fetch", "-q", "origin", SAMPLE_BASE)
    tip = _git(based.repo, "rev-parse", "FETCH_HEAD")
    _no_base(based)
    assert SAMPLE_BASE in based.fail("start-round")["error"]
    assert based.path.read_bytes() == before
    assert based.next()["action"] == "review"
    _git(based.repo, "push", "-q", "origin", f"{tip}:refs/heads/{SAMPLE_BASE}")
    redo = based.start()  # the resumed session passes no flag
    assert (redo["status"], redo["discarded"], redo["round"], redo["mode"]) == ("new", True, n, "full")
    assert based.data()["rounds"][-1]["flags"] == ["force-full"]


def test_start_round_writes_no_round_when_the_pr_cannot_be_read(based: Ledger, mod: ModuleType) -> None:
    def refuse(ctx: Any, *args: str, stdin: str | None = None) -> str:
        raise mod.LedgerError(1, "gh pr view failed", detail="no PR")

    based.monkeypatch.setattr(mod, "_gh", refuse)
    assert based.fail("start-round")["detail"] == "no PR"
    assert not based.path.exists()


def test_start_round_refuses_a_base_with_no_common_commit(based: Ledger) -> None:
    tree = _git(based.repo, "rev-parse", "HEAD^{tree}")
    orphan = _git(based.repo, "commit-tree", tree, "-m", "another history")
    _git(based.repo, "push", "-q", "--force", "origin", f"{orphan}:refs/heads/{SAMPLE_BASE}")
    assert "no common commit" in based.fail("start-round")["error"]
    assert not based.path.exists()


def test_consolidate_of_a_full_round_fails_when_the_base_cannot_be_fetched(based: Ledger) -> None:
    based.start()
    _no_base(based)
    before = based.path.read_bytes()
    assert SAMPLE_BASE in based.fail("consolidate", stdin=[])["error"]
    assert based.path.read_bytes() == before


def test_consolidate_fails_when_the_diff_cannot_be_read(led: Ledger) -> None:
    """A failed ``git diff`` is never an empty diff."""
    led.start()
    led.monkeypatch.setattr(led.mod, "_merge_base", lambda ctx, head: "0" * 40)
    assert led.fail("consolidate", stdin=[])["error"] == "git diff failed"


def test_a_check_round_does_not_read_the_base(based: Ledger) -> None:
    _f_must_fix_round_1(based)
    _no_base(based)
    out = based.start()
    assert (out["mode"], out["brief"]) == ("check", None)
    based.consolidate(0)
    assert "+the fix" in _input(based, "diff.patch").read_text()


@pytest.mark.parametrize("new_code", [False, True])
def test_start_round_committed_unadded_round_fails(led: Ledger, new_code: bool) -> None:
    """Review fix F-003: a round committed before its findings were recorded is a hand-made
    state. start-round stops with an error instead of answering no-change (an endless
    next-round / start-round loop) or stacking a new round on top of it."""
    led.start()
    led.commit_ledger()  # committed between start-round and add
    if new_code:
        _commit(led.repo, "a.py", "two\n")
    before = led.path.read_bytes()
    assert led.next()["action"] == "review"
    err = led.fail("start-round")
    assert err["error"] == "round 1 was committed before its findings were recorded"
    assert err["round"] == 1 and "hint" in err
    assert led.path.read_bytes() == before
    assert len(led.data()["rounds"]) == 1


def test_start_round_committed_unfinished_error_keys(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding()]))
    led.commit_ledger()
    err = led.fail("start-round")
    assert set(err) == {"error", "round", "open", "changed_since_round", "hint", "discarded"}


def test_set_keeps_the_chosen_option_in_the_note(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding()]))
    led.set("F-001", "accepted", note="option B: keep the flag")
    assert led.finding("F-001")["history"][-1]["note"] == "user: option B: keep the flag"


# ---------------------------------------------------------------------------
# QS-455 — triage (C-2, C-12, AC-3)
# ---------------------------------------------------------------------------


def _empty_rounds(led: Ledger, count: int) -> None:
    """``count`` finished rounds without findings, each followed by a code push."""
    for i in range(count):
        led.round(_obj())
        _commit(led.repo, "a.py", f"round {i + 1}\n")


def _t_must_fix(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding()]))


def _t_should_fix_round_2(led: Ledger) -> None:
    _empty_rounds(led, 1)
    led.start()
    led.add(_obj([_finding(severity="should-fix")]))


def _t_nice(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding(severity="nice-to-have")]))


def _t_refuted(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding(severity="should-fix", verdict="REFUTED")]))


def _t_needs_user(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding(needs_user=True, note="two fixes differ: A or B")]))


def _t_reopened_needs_user(led: Ledger) -> None:
    _accepted_round1(led)
    led.start()
    led.add(_obj([_finding(kind="REOPENS", ref="F-001", needs_user=True)], [_check("F-001")]))


def _t_challenged(led: Ledger) -> None:
    led.round(_obj([_finding()]), {"F-001": ("rejected", "user")})
    _commit(led.repo, "a.py", "two\n")
    led.start()
    led.add(_obj([_finding(kind="FLIP-FLOP", ref="F-001")]))


def _t_challenged_follow_up(
    needs_user: bool, *, empty: int = 0, severity: str = "must-fix"
) -> Callable[[Ledger], None]:
    """A re-raise of a finding the user left for a follow-up (``set --followup``) after ``empty`` clean rounds."""

    def build(led: Ledger) -> None:
        _empty_rounds(led, empty)
        led.start()
        led.add(_obj([_finding(needs_user=True)]))
        led.ok("set", "--id", "F-001", "--to", "rejected", "--by", "user", "--followup")
        led.ok("close-round")
        _commit(led.repo, "a.py", "two\n")
        led.start()
        led.add(_obj([_finding(kind="FLIP-FLOP", ref="F-001", severity=severity, needs_user=needs_user or None)]))

    return build


def _t_flip_flop(led: Ledger) -> None:
    _accepted_round1(led)
    led.start()
    led.add(_obj([_finding(kind="FLIP-FLOP", ref="F-001")], [_check("F-001")]))


def _t_needs_user_challenged(led: Ledger) -> None:
    led.round(_obj([_finding()]), {"F-001": ("rejected", "user")})
    _commit(led.repo, "a.py", "two\n")
    led.start()
    led.add(_obj([_finding(kind="FLIP-FLOP", ref="F-001", needs_user=True)]))


def _t_needs_user_flip_flop(led: Ledger) -> None:
    _accepted_round1(led)
    led.start()
    led.add(_obj([_finding(kind="FLIP-FLOP", ref="F-001", needs_user=True)], [_check("F-001")]))


def _t_fallback(severity: str) -> Callable[[Ledger], None]:
    def build(led: Ledger) -> None:
        led.start()
        led.add(_obj([_unverified(severity=severity)], mode="fallback"))

    return build


def _t_round_3(severity: str) -> Callable[[Ledger], None]:
    def build(led: Ledger) -> None:
        _empty_rounds(led, 2)
        led.start()
        led.add(_obj([_finding(severity=severity)]))

    return build


def _t_round_3_reopened_should_fix(led: Ledger) -> None:
    _empty_rounds(led, 1)
    led.round(_obj([_finding(severity="should-fix")]), {"F-001": ("accepted", None)})
    _commit(led.repo, "a.py", "fix\n")
    led.start()
    led.add(_obj([], [_check("F-001", "STILL-PRESENT")]))


def _t_round_3_reopened_must_fix(led: Ledger) -> None:
    _empty_rounds(led, 1)
    led.round(_obj([_finding()]), {"F-001": ("accepted", None)})
    _commit(led.repo, "a.py", "fix\n")
    led.start()
    led.add(_obj([_finding(kind="REOPENS", ref="F-001")], [_check("F-001")]))


def _t_round_3_refuted_should_fix(led: Ledger) -> None:
    _empty_rounds(led, 2)
    led.start()
    led.add(_obj([_finding(severity="should-fix", verdict="REFUTED")]))


def _t_needs_user_in(round_n: int, severity: str) -> Callable[[Ledger], None]:
    """A finding that carries a question (``needs_user``), reported in round ``round_n``."""

    def build(led: Ledger) -> None:
        _empty_rounds(led, round_n - 1)
        led.start()
        led.add(_obj([_finding(severity=severity, needs_user=True, note="two fixes differ: A or B")]))

    return build


def _t_flip_flop_in(round_n: int, severity: str) -> Callable[[Ledger], None]:
    """Round ``round_n`` undoes F-001, accepted and fixed one round earlier: F-002 is the flip-flop."""

    def build(led: Ledger) -> None:
        _empty_rounds(led, round_n - 2)
        _accepted_round1(led)
        led.start()
        led.add(_obj([_finding(severity=severity, kind="FLIP-FLOP", ref="F-001")], [_check("F-001")]))

    return build


def _t_challenged_in(round_n: int, severity: str) -> Callable[[Ledger], None]:
    """Round ``round_n`` raises F-001 again, which the user rejected one round earlier."""

    def build(led: Ledger) -> None:
        _empty_rounds(led, round_n - 2)
        led.round(_obj([_finding()]), {"F-001": ("rejected", "user")})
        _commit(led.repo, "a.py", "two\n")
        led.start()
        led.add(_obj([_finding(severity=severity, kind="FLIP-FLOP", ref="F-001")]))

    return build


def _t_round_3_fallback(severity: str) -> Callable[[Ledger], None]:
    def build(led: Ledger) -> None:
        _empty_rounds(led, 2)
        led.start()
        led.add(_obj([_unverified(severity=severity)], mode="fallback"))

    return build


_SKIPPED = ("rejected", "default-skip", "default-skip: skip")
_FOLLOW_UP = ("rejected", "default-skip", "default-skip: follow-up")


def _t_grave_in(round_n: int, severity: str = "should-fix", **kw: Any) -> Callable[[Ledger], None]:
    """A ``PLAUSIBLE`` finding the verifier says would be must-fix if true, reported in round ``round_n``."""

    def build(led: Ledger) -> None:
        _empty_rounds(led, round_n - 1)
        led.start()
        led.add(_obj([{**_finding(severity=severity, verdict="PLAUSIBLE", **kw), "grave_if_true": True}]))

    return build


# case → (builder, finding ID, bucket, decision): decision is ("user", recommended) or (to, by, history note).
_TRIAGE_CASES: dict[str, tuple[Callable[[Ledger], None], str, str, tuple[str, ...]]] = {
    "must-fix": (_t_must_fix, "F-001", "Blocking", ("accepted", "auto", "auto: fix")),
    "should-fix-round-2": (_t_should_fix_round_2, "F-001", "Blocking", ("accepted", "auto", "auto: fix")),
    "nice-to-have": (_t_nice, "F-001", "Nice-to-have", ("rejected", "default-skip", "default-skip: skip")),
    "refuted": (_t_refuted, "F-001", "Dropped by verifier", ("rejected", "verifier", "verifier: skip")),
    "needs-user": (_t_needs_user, "F-001", "Discuss", ("user", "fix")),
    "reopened-needs-user": (_t_reopened_needs_user, "F-001", "Discuss", ("user", "fix")),
    "challenged": (_t_challenged, "F-001", "FLIP-FLOP", ("user", "skip")),
    "flip-flop": (_t_flip_flop, "F-002", "FLIP-FLOP", ("user", "skip")),
    # Review fix F-013: still the user's (Discuss outranks FLIP-FLOP), but the recommended
    # option keeps the earlier decision, as for any flip-flop.
    "needs-user-outranks-flip-flop": (_t_needs_user_flip_flop, "F-002", "Discuss", ("user", "skip")),
    "needs-user-outranks-challenged": (_t_needs_user_challenged, "F-001", "Discuss", ("user", "skip")),
    # Review fix F-011: keeping an earlier follow-up decision is "follow-up", not "skip".
    "challenged-follow-up": (_t_challenged_follow_up(False), "F-001", "FLIP-FLOP", ("user", "follow-up")),
    "needs-user-challenged-follow-up": (_t_challenged_follow_up(True), "F-001", "Discuss", ("user", "follow-up")),
    "fallback-must-fix": (_t_fallback("must-fix"), "F-001", "Unverified", ("user", "fix")),
    "fallback-should-fix": (_t_fallback("should-fix"), "F-001", "Unverified", ("user", "skip")),
    "fallback-nice-to-have": (
        _t_fallback("nice-to-have"),
        "F-001",
        "Nice-to-have",
        ("rejected", "default-skip", "default-skip: skip"),
    ),
    "round-3-should-fix-new": (
        _t_round_3("should-fix"),
        "F-001",
        "Late should-fix",
        ("rejected", "default-skip", "default-skip: follow-up"),
    ),
    "round-3-should-fix-reopened": (
        _t_round_3_reopened_should_fix,
        "F-001",
        "Late should-fix",
        ("rejected", "default-skip", "default-skip: follow-up"),
    ),
    "round-3-must-fix": (_t_round_3("must-fix"), "F-001", "Blocking", ("accepted", "auto", "auto: fix")),
    "round-3-must-fix-reopened": (
        _t_round_3_reopened_must_fix,
        "F-001",
        "Blocking",
        ("accepted", "auto", "auto: fix"),
    ),
    "round-3-refuted-should-fix": (
        _t_round_3_refuted_should_fix,
        "F-001",
        "Dropped by verifier",
        ("rejected", "verifier", "verifier: skip"),
    ),
    # QS-479 C5 — a question, a flip-flop, a challenge or an unverified round reaches the user
    # only for a must-fix, or for a should-fix in rounds 1 and 2; QS-560: a nice-to-have that
    # carries a question is never asked, at any round — it is skipped by default.
    "needs-user-nice-to-have": (_t_needs_user_in(1, "nice-to-have"), "F-001", "Nice-to-have", _SKIPPED),
    "round-2-needs-user-nice-to-have": (_t_needs_user_in(2, "nice-to-have"), "F-001", "Nice-to-have", _SKIPPED),
    "round-2-needs-user-should-fix": (_t_needs_user_in(2, "should-fix"), "F-001", "Discuss", ("user", "fix")),
    "round-3-needs-user-nice-to-have": (_t_needs_user_in(3, "nice-to-have"), "F-001", "Nice-to-have", _SKIPPED),
    "round-3-needs-user-should-fix": (_t_needs_user_in(3, "should-fix"), "F-001", "Late should-fix", _FOLLOW_UP),
    "round-3-needs-user-must-fix": (_t_needs_user_in(3, "must-fix"), "F-001", "Discuss", ("user", "fix")),
    "flip-flop-nice-to-have": (_t_flip_flop_in(2, "nice-to-have"), "F-002", "Nice-to-have", _SKIPPED),
    "challenged-nice-to-have": (_t_challenged_in(2, "nice-to-have"), "F-001", "Nice-to-have", _SKIPPED),
    "round-2-flip-flop-should-fix": (_t_flip_flop_in(2, "should-fix"), "F-002", "FLIP-FLOP", ("user", "skip")),
    "round-3-flip-flop-should-fix": (_t_flip_flop_in(3, "should-fix"), "F-002", "Late should-fix", _FOLLOW_UP),
    "round-3-challenged-should-fix": (_t_challenged_in(3, "should-fix"), "F-001", "Late should-fix", _FOLLOW_UP),
    "round-3-flip-flop-must-fix": (_t_flip_flop_in(3, "must-fix"), "F-002", "FLIP-FLOP", ("user", "skip")),
    "round-3-fallback-should-fix": (_t_round_3_fallback("should-fix"), "F-001", "Late should-fix", _FOLLOW_UP),
    "round-3-fallback-must-fix": (_t_round_3_fallback("must-fix"), "F-001", "Unverified", ("user", "fix")),
    # A grave finding that cannot be proven goes to the user at any round — it is neither fixed by
    # default (rounds 1-2) nor skipped as a late should-fix (round 3 on).
    "grave-if-true-round-1": (_t_grave_in(1), "F-001", "Grave if true", ("user", "fix")),
    "grave-if-true-round-3": (_t_grave_in(3), "F-001", "Grave if true", ("user", "fix")),
    "grave-if-true-round-3-with-a-question": (
        _t_grave_in(3, needs_user=True),
        "F-001",
        "Grave if true",
        ("user", "fix"),
    ),
    "grave-if-true-round-1-with-a-question": (_t_grave_in(1, needs_user=True), "F-001", "Discuss", ("user", "fix")),
    # QS-560: a nice-to-have question is no longer asked, but grave if true it still reaches the user.
    "grave-if-true-round-1-nice-to-have-with-a-question": (
        _t_grave_in(1, severity="nice-to-have", needs_user=True),
        "F-001",
        "Grave if true",
        ("user", "fix"),
    ),
}


@pytest.mark.parametrize("case", sorted(_TRIAGE_CASES))
def test_triage_buckets(led: Ledger, case: str) -> None:
    """C-12, first match — one case per bucket and per outranking pair."""
    build, fid, bucket, decision = _TRIAGE_CASES[case]
    build(led)
    out = led.ok("triage")
    assert out["round"] == led.data()["rounds"][-1]["n"]
    f = led.finding(fid)
    if decision[0] == "user":
        assert out["applied"] == []
        assert out["user"] == [
            {
                "id": fid,
                "bucket": bucket,
                "severity": f["severity"],
                "title": "a title",
                "note": f["note"],
                "recommended": decision[1],
                "where": f["where"],
            }
        ]
        assert f["state"] == "open"
        return
    to, by, note = decision
    assert out == {
        "round": out["round"],
        "applied": [{"id": fid, "bucket": bucket, "to": to, "by": by}],
        "user": [],
        "settled": [],
    }
    assert (f["state"], f["decided_round"]) == (to, out["round"])
    assert f["rejected_by"] == (by if to == "rejected" else None)
    assert f["history"][-1]["note"] == note
    led.ok("close-round")


def test_triage_mixed_round_decides_only_the_automatic_buckets(led: Ledger) -> None:
    led.start()
    led.add(
        _obj(
            [
                _finding("C-1"),
                _finding("C-2", needs_user=True),
                _finding("C-3", severity="nice-to-have"),
                _finding("C-4", severity="should-fix", verdict="REFUTED"),
            ]
        )
    )
    out = led.ok("triage")
    assert [(a["id"], a["bucket"]) for a in out["applied"]] == [
        ("F-001", "Blocking"),
        ("F-003", "Nice-to-have"),
        ("F-004", "Dropped by verifier"),
    ]
    assert [u["id"] for u in out["user"]] == ["F-002"]
    assert led.fail("close-round")["open"] == ["F-002"]
    led.set("F-002", "rejected", "user")  # the user's "skip"
    led.ok("close-round")


def test_triage_idempotent(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding("C-1"), _finding("C-2", needs_user=True)]))
    first = led.ok("triage")
    saved = led.path.read_text(encoding="utf-8")
    again = led.ok("triage")
    assert led.path.read_text(encoding="utf-8") == saved
    assert again == {"round": 1, "applied": [], "user": first["user"], "settled": []}
    led.set("F-002", "accepted")
    led.commit_ledger()
    committed = led.path.read_text(encoding="utf-8")
    assert led.ok("triage") == {"round": 1, "applied": [], "user": [], "settled": []}  # a finished round: nothing to do
    assert led.path.read_text(encoding="utf-8") == committed
    assert _git(led.repo, "status", "--porcelain") == ""


def test_triage_requires_added_round(led: Ledger) -> None:
    assert "triage" in led.fail("triage")["error"]  # no round at all
    assert not led.path.exists()
    led.start()
    before = led.path.read_text(encoding="utf-8")
    led.fail("triage")  # started, not added
    assert led.path.read_text(encoding="utf-8") == before


def test_triage_decides_a_committed_unfinished_round(led: Ledger) -> None:
    """next-round rule 4 routes a committed round with open findings here."""
    led.start()
    led.add(_obj([_finding()]))
    led.commit_ledger()
    assert led.next()["action"] == "triage"
    assert led.ok("triage")["applied"][0]["to"] == "accepted"
    led.ok("close-round")


def test_triage_accepted_flip_flop_default_cannot_happen_but_supersede_is_shared(led: Ledger) -> None:
    """The user's "fix" on a FLIP-FLOP goes through ``set``: same supersede code as before."""
    _t_flip_flop(led)
    assert [u["id"] for u in led.ok("triage")["user"]] == ["F-002"]
    assert led.set("F-002", "accepted")["superseded"] == "F-001"


# ---------------------------------------------------------------------------
# QS-455 — next-round (C-1, AC-1)
# ---------------------------------------------------------------------------


def _accepting_rounds(led: Ledger, count: int) -> None:
    """``count`` rounds, each accepting one new finding and resolving the previous one; fixes are pushed between."""
    for i in range(1, count + 1):
        checks = [_check(f"F-{i - 1:03d}")] if i > 1 else []
        led.round(_obj([_finding()], checks), {f"F-{i:03d}": ("accepted", None)})
        if i < count:
            _commit(led.repo, "a.py", f"fix {i}\n")


def _n_no_ledger(led: Ledger) -> None:
    pass


def _n_started_not_added(led: Ledger) -> None:
    led.start()


def _n_open(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding()]))


def _n_decided_uncommitted(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding()]))
    led.set("F-001", "accepted")


def _n_clean_round_1(led: Ledger) -> None:
    led.round(_obj())


def _n_unchecked(led: Ledger) -> None:
    _accepted_round1(led)
    led.round(_obj(mode="fallback"))


def _n_unchecked_and_fix(led: Ledger) -> None:
    _accepted_round1(led)
    led.round(_obj([_unverified()], mode="fallback"), {"F-002": ("accepted", None)})


def _n_fix_pending(led: Ledger) -> None:
    led.round(_obj([_finding()]), {"F-001": ("accepted", None)})


def _n_fix_committed(led: Ledger) -> None:
    _accepted_round1(led)


def _n_rounds(count: int) -> Callable[[Ledger], None]:
    return lambda led: _accepting_rounds(led, count)


def _n_at_cap_fix_committed(led: Ledger) -> None:
    _accepting_rounds(led, 4)
    _commit(led.repo, "a.py", "fix 4\n")


def _n_extended(led: Ledger) -> None:
    _accepting_rounds(led, 4)
    led.ok("cap", "--decision", "extend")
    led.commit_ledger()


def _n_extended_uncommitted(led: Ledger) -> None:
    _accepting_rounds(led, 4)
    led.ok("cap", "--decision", "extend")


def _n_extended_round_5(led: Ledger) -> None:
    _n_extended(led)
    _commit(led.repo, "a.py", "fix 4\n")
    led.round(_obj([_finding()], [_check("F-004")]), {"F-005": ("accepted", None)})


def _n_closed_uncommitted(led: Ledger) -> None:
    _accepting_rounds(led, 4)
    led.ok("cap", "--decision", "finish", "--note", "good enough")


def _n_closed_committed(led: Ledger) -> None:
    _n_closed_uncommitted(led)
    led.commit_ledger()


def _n_reviewed_again_after_close(led: Ledger) -> None:
    _n_closed_committed(led)
    led.start("--force-full")


def _n_resolved_round_2(led: Ledger) -> None:
    _accepted_round1(led)
    led.round(_obj([], [_check("F-001")]))


def _n_code_after_clean_round(led: Ledger) -> None:
    led.round(_obj())
    _commit(led.repo, "a.py", "landed after the review\n")


def _n_code_after_resolved_round_2(led: Ledger) -> None:
    _n_resolved_round_2(led)
    _commit(led.repo, "a.py", "landed after the review\n")


def _n_unknown_head_after_clean_round(led: Ledger) -> None:
    led.round(_obj())
    data = led.data()
    data["rounds"][-1]["head"] = "0" * 40  # not a commit of this repo: nothing provable
    led.write(data)
    led.commit_ledger()


def _tally(*must_fix: int) -> list[dict[str, int]]:
    """The ``tally`` of rounds that each reported ``must_fix[i]`` findings, all of them ``must-fix``."""
    return [{"round": i, "findings": k, "must_fix": k} for i, k in enumerate(must_fix, start=1)]


# case → (builder, action, reason or None, fields)
_NEXT_CASES: dict[str, tuple[Callable[[Ledger], None], str, str | None, dict[str, Any]]] = {
    "r1-no-ledger": (_n_no_ledger, "review", None, {"round": 0, "max": 4, "tally": []}),
    "r2-closed-uncommitted": (_n_closed_uncommitted, "done", None, {"round": 4, "fix": ["F-004"]}),
    "r2-closed-committed": (_n_closed_committed, "done", None, {"round": 4}),
    "r3-started-not-added": (_n_started_not_added, "review", None, {"round": 1}),
    "r3-review-again-after-close": (_n_reviewed_again_after_close, "review", None, {"round": 5}),
    "r4-open": (_n_open, "triage", None, {"open": ["F-001"], "fix": []}),
    "r4-decided-uncommitted": (_n_decided_uncommitted, "triage", None, {"open": [], "fix": ["F-001"]}),
    "r4-extend-uncommitted": (_n_extended_uncommitted, "triage", None, {"max": 5}),
    # A clean loop does not hand unreviewed code to finish-task.
    "r5-code-after-clean-round": (_n_code_after_clean_round, "review", None, {"round": 1}),
    "r5-code-after-resolved-round-2": (_n_code_after_resolved_round_2, "review", None, {"round": 2}),
    "r6-unknown-head-is-not-a-change": (_n_unknown_head_after_clean_round, "done", None, {"round": 1}),
    "r6-clean-round-1": (_n_clean_round_1, "done", None, {"round": 1}),
    "r6-resolved-in-round-2": (
        _n_resolved_round_2,
        "done",
        None,
        {"round": 2, "fix": [], "unchecked": [], "tally": _tally(1, 0)},
    ),
    "r7-fallback-unchecked": (_n_unchecked, "ask-user", "unverified", {"fix": [], "unchecked": ["F-001"]}),
    "r8-at-cap": (
        _n_rounds(4),
        "ask-user",
        "cap",
        {"round": 4, "max": 4, "fix": ["F-004"], "tally": _tally(1, 1, 1, 1)},
    ),
    "r8-at-cap-fix-committed": (
        _n_at_cap_fix_committed,
        "ask-user",
        "cap",
        {"round": 4, "tally": _tally(1, 1, 1, 1)},
    ),
    "r8-extended-round-5": (
        _n_extended_round_5,
        "ask-user",
        "cap",
        {"round": 5, "max": 5, "tally": _tally(1, 1, 1, 1, 1)},
    ),
    "r9-fix-committed": (_n_fix_committed, "review", None, {"fix": ["F-001"]}),
    "r10-fix-pending": (_n_fix_pending, "fix-then-review", None, {"round": 1, "fix": ["F-001"], "unchecked": []}),
    "r10-below-cap": (_n_rounds(3), "fix-then-review", None, {"round": 3, "max": 4, "fix": ["F-003"]}),
    "r10-extended": (_n_extended, "fix-then-review", None, {"round": 4, "max": 5, "fix": ["F-004"]}),
    "r10-fallback-unchecked-and-fix": (
        _n_unchecked_and_fix,
        "fix-then-review",
        None,
        {"fix": ["F-002"], "unchecked": ["F-001"]},
    ),
}


@pytest.mark.parametrize("case", sorted(_NEXT_CASES))
def test_next_round_rule_table(led: Ledger, case: str) -> None:
    """First match: every row of the rule table, and its boundaries."""
    build, action, reason, fields = _NEXT_CASES[case]
    build(led)
    out = led.next()
    extra = {"fix-then-review": {"findings"}, "ask-user": {"question", "findings"}}.get(action, set())
    assert set(out) == {"action", "round", "max", "fix", "unchecked", "open", "reason", "tally"} | extra
    assert out["action"] == action, out
    assert [row["round"] for row in out["tally"]] == [
        r["n"] for r in (led.data()["rounds"] if led.path.exists() else [])
    ]
    assert all(set(row) == {"round", "findings", "must_fix"} for row in out["tally"])
    assert isinstance(out["reason"], str) and out["reason"]
    if reason is not None:
        assert out["reason"] == reason
    else:
        assert out["reason"] not in ("cap", "unverified")
    assert {k: out[k] for k in fields} == fields


def test_next_round_gives_the_findings_to_fix(led: Ledger) -> None:
    _n_fix_pending(led)
    out = led.next()
    assert [f["id"] for f in out["findings"]] == out["fix"] == ["F-001"]
    assert set(out["findings"][0]) == {"id", "severity", "where", "title", "note", "evidence", "reproduces_when"}


@pytest.mark.parametrize(
    ("build", "first", "then"),
    [
        (_n_rounds(4), "fix and run one more round", "cap --issue 7 --decision extend"),
        (_n_unchecked, "re-run the round", "--force-full"),
    ],
)
def test_next_round_ask_user_carries_the_question(
    led: Ledger, build: Callable[[Ledger], None], first: str, then: str
) -> None:
    """The question and its options are the script's; the recommended option is the first one."""
    build(led)
    question = led.next()["question"]
    assert question["text"]
    assert [option["label"] for option in question["options"]] == [first, "finish"]
    assert then in question["options"][0]["then"]
    assert "cap --issue 7 --decision finish" in question["options"][1]["then"]


@pytest.mark.parametrize(("build", "named"), [(_n_rounds(4), "fix"), (_n_unchecked, "unchecked")])
def test_next_round_ask_user_names_its_findings(led: Ledger, build: Callable[[Ledger], None], named: str) -> None:
    """QS-524 AC-3 — each finding the question names comes with its title and its ``where``."""
    build(led)
    out = led.next()
    assert [f["id"] for f in out["findings"]] == out[named] != []
    for entry in out["findings"]:
        f = led.finding(entry["id"])
        assert entry == {"id": f["id"], "title": f["title"], "where": f["where"]}
        assert f"{f['id']} ({f['title']})" in out["question"]["text"]


def test_next_round_done_refuses_uncommitted_work(led: Ledger) -> None:
    """The loop does not end over work that is not committed; a fix in progress is no obstacle."""
    led.round(_obj())
    (led.repo / "new.py").write_text("x\n", encoding="utf-8")
    err = led.fail("next-round")
    assert err["files"] == ["new.py"] and err["hint"]
    _git(led.repo, "add", "new.py")
    _git(led.repo, "commit", "-q", "-m", "more code")
    assert led.next()["action"] == "review"  # once committed, it is reviewed


def test_next_round_corrupt_ledger_exits_2(led: Ledger) -> None:
    led.path.parent.mkdir(parents=True)
    led.path.write_text("{not json", encoding="utf-8")
    assert "corrupt" in led.fail("next-round", code=2)["error"]


@pytest.mark.parametrize("case", sorted(_NEXT_CASES))
def test_next_round_is_read_only(led: Ledger, case: str) -> None:
    _NEXT_CASES[case][0](led)
    before = led.path.read_bytes() if led.path.exists() else None
    status = _git(led.repo, "status", "--porcelain", "--untracked-files=all")
    head = _head(led.repo)
    assert led.next() == led.next()
    assert (led.path.read_bytes() if led.path.exists() else None) == before
    assert _git(led.repo, "status", "--porcelain", "--untracked-files=all") == status
    assert _head(led.repo) == head


# ---------------------------------------------------------------------------
# QS-455 — cap (C-3, AC-2)
# ---------------------------------------------------------------------------


def test_cap_finish_records_closed(led: Ledger) -> None:
    _accepting_rounds(led, 4)
    out = led.ok("cap", "--decision", "finish", "--note", "good enough")
    assert out == {"decision": "finish", "closed": {"round": 4, "note": "good enough"}}
    assert led.data()["closed"] == {"round": 4, "note": "good enough"}
    assert led.next()["action"] == "done"
    assert led.finding("F-004")["state"] == "accepted"  # left as it was: the PR comment lists it


def test_cap_finish_without_note(led: Ledger) -> None:
    _n_unchecked(led)
    assert led.ok("cap", "--decision", "finish")["closed"] == {"round": 2, "note": None}


def test_cap_extend_raises_the_cap_by_one_round(led: Ledger) -> None:
    _accepting_rounds(led, 4)
    assert led.ok("cap", "--decision", "extend") == {"decision": "extend", "max_review_rounds": 5}
    assert led.data()["max_review_rounds"] == 5
    assert "closed" not in led.data()


@pytest.mark.parametrize("decision", ["finish", "extend"])
@pytest.mark.parametrize("state", ["no-ledger", "fix-pending", "done", "triage"])
def test_cap_requires_ask_user(led: Ledger, decision: str, state: str) -> None:
    builders = {"no-ledger": _n_no_ledger, "fix-pending": _n_fix_pending, "done": _n_clean_round_1, "triage": _n_open}
    builders[state](led)
    before = led.path.read_bytes() if led.path.exists() else None
    err = led.fail("cap", "--decision", decision)
    assert err["action"] == led.next()["action"] != "ask-user"
    assert (led.path.read_bytes() if led.path.exists() else None) == before


def test_cap_extend_only_answers_the_cap(led: Ledger) -> None:
    _n_unchecked(led)
    before = led.path.read_bytes()
    assert led.fail("cap", "--decision", "extend")["reason"] == "unverified"
    assert led.path.read_bytes() == before


def test_cap_bad_decision_is_a_usage_error(led: Ledger) -> None:
    assert led.fail("cap", "--decision", "maybe")["error"].startswith("usage:")


# ---------------------------------------------------------------------------
# QS-455 PR 456, review round 2 — requested rounds (F-017, F-018, F-019)
# ---------------------------------------------------------------------------


def test_start_round_redoes_a_discarded_requested_round(led: Ledger) -> None:
    """A round the user asked for ("Review again") and that was interrupted before ``add`` is
    redone as it was opened, not answered ``no-change``."""
    led.round(_obj())
    first = led.start("--force-full")
    assert (first["round"], first["mode"]) == (2, "full")
    assert led.data()["rounds"][-1]["flags"] == ["force-full"]
    assert led.next()["action"] == "review"  # rule 3: started, never recorded
    redo = led.start()  # the resumed session passes no flag
    assert (redo["status"], redo["discarded"]) == ("new", True)
    assert (redo["round"], redo["mode"]) == (2, "full")
    assert redo["roster"] == first["roster"]
    assert led.data()["rounds"][-1]["flags"] == ["force-full"]


def test_start_round_redo_of_a_plain_round_is_unchanged(led: Ledger) -> None:
    led.round(_obj())
    _commit(led.repo, "a.py", "two\n")
    assert led.start()["mode"] == "full"
    redo = led.start()
    assert (redo["discarded"], redo["round"], redo["reason"]) == (True, 2, None)
    assert led.data()["rounds"][-1]["flags"] == []


def test_start_round_refuses_a_requested_round_before_the_fix(led: Ledger) -> None:
    """A round requested while the last round's accepted findings are not fixed would
    reopen them as STILL-PRESENT one round later — and skip a should-fix as "late"."""
    flag = "--force-full"
    led.round(_obj([_finding(severity="should-fix")]), {"F-001": ("accepted", None)})
    before = led.path.read_bytes()
    err = led.fail("start-round", flag)
    assert err["error"] == "round 1 has accepted findings that are not fixed yet"
    assert (err["round"], err["fix"], err["discarded"]) == (1, ["F-001"], False)
    assert "--fixed-no-commit" in err["hint"]
    assert led.path.read_bytes() == before
    _commit(led.repo, "a.py", "the fix\n")
    assert led.start(flag)["round"] == 2  # once the fix is committed the request is served


def test_start_round_fixed_no_commit_declares_a_fix_without_a_commit(led: Ledger) -> None:
    """DEC-24 / F-001: the one way past that refusal is to say the fix left no commit."""
    led.round(_obj([_finding()]), {"F-001": ("accepted", None)})
    assert led.next()["action"] == "fix-then-review"
    assert led.start()["status"] == "no-change"
    out = led.start("--fixed-no-commit")
    assert (out["status"], out["round"], out["mode"], out["reason"]) == ("new", 2, "full", "fixed without a commit")
    assert led.data()["rounds"][-1]["flags"] == ["fixed-no-commit"]
    led.add(_obj([], [_check("F-001")]))
    led.commit_ledger()
    assert led.next()["action"] == "done"


def test_start_round_requested_round_is_served_when_only_unchecked_findings_remain(led: Ledger) -> None:
    """The ``unverified`` question's "re-run the round" is ``--force-full`` on unchecked findings."""
    _n_unchecked(led)
    assert led.next()["reason"] == "unverified"
    assert led.start("--force-full")["round"] == 3


@pytest.mark.parametrize("decided", [False, True])
def test_start_round_refuses_to_discard_a_recorded_round(led: Ledger, decided: bool) -> None:
    """F-019: a round ``add`` recorded — with the user's decisions — is not reset by a new
    request; it is finished by ``triage`` first."""
    led.start()
    led.add(_obj([_finding(needs_user=True)]))
    if decided:
        led.set("F-001", "accepted", note="option B")
    before = led.path.read_bytes()
    err = led.fail("start-round", "--force-full")
    assert err["error"] == "round 1 is recorded but not committed"
    assert (err["round"], err["discarded"]) == (1, False)
    assert "next-round" in err["hint"]
    assert led.path.read_bytes() == before
    assert led.next()["action"] == "triage"


def test_start_round_refuses_to_discard_an_uncommitted_cap_answer(led: Ledger) -> None:
    _accepting_rounds(led, 4)
    led.ok("cap", "--decision", "extend")
    err = led.fail("start-round", "--force-full")
    assert err["error"] == "round 4 is recorded but not committed"
    assert led.data()["max_review_rounds"] == 5


# ---------------------------------------------------------------------------
# QS-455 PR 456, review round 3 — F-021
# ---------------------------------------------------------------------------


def test_start_round_fixed_no_commit_passes_the_refusal_with_force_full(led: Ledger) -> None:
    """A fix declared without a commit is not "not fixed yet", whatever else is asked."""
    led.round(_obj([_finding()]), {"F-001": ("accepted", None)})
    out = led.start("--fixed-no-commit", "--force-full")
    assert (out["status"], out["round"], out["mode"], out["reason"]) == ("new", 2, "full", "fixed without a commit")
    assert led.data()["rounds"][-1]["flags"] == ["force-full", "fixed-no-commit"]


def test_start_round_redo_of_a_fixed_no_commit_round_accepts_force_full(led: Ledger) -> None:
    """The flags of an interrupted --fixed-no-commit round are merged, not refused."""
    led.round(_obj([_finding()]), {"F-001": ("accepted", None)})
    led.start("--fixed-no-commit")  # interrupted before add
    redo = led.start("--force-full")  # "Review again" in the resumed session
    assert (redo["status"], redo["discarded"], redo["round"]) == ("new", True, 2)
    assert redo["reason"] == "fixed without a commit"
    assert led.data()["rounds"][-1]["flags"] == ["force-full", "fixed-no-commit"]


# ---------------------------------------------------------------------------
# Follow-ups: `followups` lists what the loop leaves behind, `followup` files
# a group as one linked issue or drops it, `finish` ends the loop
# ---------------------------------------------------------------------------

STORY_REL = SAMPLE_NAMES.story_path(ISSUE)
_D1 = "- D-1 — Retry on timeout — the poller in a.py:10 never retries. Free."
_D2 = f"- D-2 — Fix the lock — b.py:3 races. Blocked by #{ISSUE}."
_BODY = "## Why this exists\n\nIt races.\n\n## Scope\n\nThe lock.\n\n## Done when\n\nIt does not."


def _story(led: Ledger, *entries: str) -> None:
    """The story with ``entries`` under ``### Found during implementation``; untracked."""
    text = (
        "# SMP-7\n\n## Follow-ups\n\n- a planner's follow-up, not the implement agent's\n\n"
        "### Found during implementation\n\n" + "\n".join(entries) + "\n\n## Adversarial Review Notes\n\n"
        "- D-9 — Outside — not in the section. Free.\n"
    )
    path = led.repo / STORY_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _late(led: Ledger) -> None:
    """Round 3 with one should-fix: ``triage`` skips it as ``Late should-fix`` (F-001); committed."""
    _empty_rounds(led, 2)
    led.start()
    led.add(_obj([_finding(severity="should-fix", title="late one", where="a.py:3")]))
    led.ok("triage")
    led.ok("close-round")


def _fu(led: Ledger) -> dict[str, Any]:
    return led.ok("followups")


def _keys(out: dict[str, Any]) -> list[str]:
    return [c["key"] for c in out["candidates"]]


def _cand(out: dict[str, Any], key: str) -> dict[str, Any]:
    return next(c for c in out["candidates"] if c["key"] == key)


def _drop(led: Ledger, keys: str, reason: str = "not yet") -> dict[str, Any]:
    return led.ok("followup", "--keys", keys, "--drop", reason)


class FakeIssues:
    """Stands in for the GitHub calls of ``followup``: the open issues, their bodies, the creation, the links."""

    def __init__(self, mod: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
        self.open: list[dict[str, Any]] = []
        self.bodies: dict[int, str] = {}
        self.created: list[dict[str, Any]] = []
        self.linked: list[tuple[int, int | None, list[int]]] = []
        self.create_answer: dict[str, Any] | None = None
        self.link_status = "added"
        monkeypatch.setattr(mod.issue_links, "read_open_issues", lambda: self.open)
        monkeypatch.setattr(mod.issue_links, "read_links", lambda number: {"body": self.bodies[number]})
        monkeypatch.setattr(mod.issue_links, "add_links", self._add_links)
        monkeypatch.setattr(mod.create_issue, "create_linked", self._create)

    def exists(self, number: int, title: str, body: str, parent: int | None = None) -> None:
        self.open.append({"number": number, "title": title, "parent": {"number": parent} if parent else None})
        self.bodies[number] = body

    def _links(self, parent: int | None, blocked_by: list[int]) -> list[dict[str, Any]]:
        targets = ([("parent", parent)] if parent is not None else []) + [("blocked_by", n) for n in blocked_by]
        return [{"type": kind, "target": n, "status": self.link_status, "detail": ""} for kind, n in targets]

    def _add_links(self, issue: int, parent: int | None = None, blocked_by: Any = ()) -> list[dict[str, Any]]:
        self.linked.append((issue, parent, list(blocked_by)))
        return self._links(parent, list(blocked_by))

    def _create(self, title: str, body: str, labels: list[str], parent: int, blocked_by: list[int]) -> dict[str, Any]:
        if self.create_answer is not None:
            return self.create_answer
        self.created.append(
            {"title": title, "body": body, "labels": labels, "parent": parent, "blocked_by": blocked_by}
        )
        return {"issue_number": 100 + len(self.created), "links": self._links(parent, blocked_by)}


@pytest.fixture
def issues(led: Ledger, mod: ModuleType) -> FakeIssues:
    return FakeIssues(mod, led.monkeypatch)


def _file(led: Ledger, keys: str, title: str = "Fix the lock", *extra: str, kind: str = "bug") -> dict[str, Any]:
    return led.ok("followup", "--keys", keys, "--title", title, "--kind", kind, *extra, stdin=_BODY)


# -- followups: the candidates ---------------------------------------------------


def test_followups_lists_late_should_fix(led: Ledger) -> None:
    _late(led)
    out = _fu(led)
    assert out["closed"] is None and out["malformed"] == [] and out["recorded"] == []
    assert out["candidates"] == [
        {
            "key": "F-001",
            "kind": "finding",
            "why": "late-should-fix",
            "title": "late one",
            "blocked": True,
            "round": 3,
            "source": "sph-review-edge-case-hunter",
            "verdict": "CONFIRMED",
            "severity": "should-fix",
            "where": "a.py:3",
            "note": None,
            "evidence": "a.py:1",
            "reproduces_when": "an input",
        }
    ]


def test_followups_late_survives_a_duplicate(led: Ledger) -> None:
    """A later ``duplicate`` note only appends — the decision entry still says late."""
    _late(led)
    _commit(led.repo, "a.py", "round 4\n")
    led.round(_obj([_finding(severity="should-fix", kind="DUPLICATE", ref="F-001")]))
    assert led.finding("F-001")["history"][-1]["note"].startswith("duplicate: ")
    assert _keys(_fu(led)) == ["F-001"]


def test_followups_unfixed_at_stop(led: Ledger) -> None:
    _accepting_rounds(led, 4)
    led.ok("cap", "--decision", "finish", "--note", "good enough")
    led.commit_ledger()
    out = _fu(led)
    assert out["closed"] == {"round": 4, "note": "good enough"}
    assert [(c["key"], c["why"], c["blocked"]) for c in out["candidates"]] == [("F-004", "unfixed-at-stop", True)]


def _left_for_a_followup(led: Ledger) -> None:
    """Round 1: F-001 is a pre-existing bug the user leaves for a follow-up, F-002 a plain skip; committed."""
    led.start()
    pre = _finding("C-1", severity="should-fix", title="[discuss] Pre-existing: stale lock", needs_user=True)
    led.add(_obj([pre, _finding("C-2", severity="should-fix", title="other", needs_user=True)]))
    led.ok("set", "--id", "F-001", "--to", "rejected", "--by", "user", "--followup")
    led.set("F-002", "rejected", "user")
    led.ok("close-round")


def test_set_followup_makes_a_user_rejection_a_candidate(led: Ledger) -> None:
    _left_for_a_followup(led)
    f = led.finding("F-001")
    assert (f["state"], f["rejected_by"]) == ("rejected", "user")
    assert f["history"][-1]["note"] == "user: left for a follow-up"
    out = _fu(led)
    assert [(c["key"], c["why"]) for c in out["candidates"]] == [("F-001", "user-follow-up")]
    _commit(led.repo, "a.py", "after the fix\n")
    led.round(_obj())  # a clean delta round: the loop is done
    err = led.fail("finish")
    assert err["keys"] == ["F-001"]
    _drop(led, "F-001", "tracked elsewhere")
    assert _fu(led)["candidates"] == []


@pytest.mark.parametrize(
    ("empty", "needs_user"),
    [(0, False), (1, False), (1, True)],
    ids=["round-2", "round-3", "round-3-needs-user"],
)
def test_followups_keeps_a_challenged_follow_up_skipped_by_default(led: Ledger, empty: int, needs_user: bool) -> None:
    _t_challenged_follow_up(needs_user, empty=empty, severity="nice-to-have")(led)
    led.ok("triage")
    f = led.finding("F-001")
    assert (f["state"], f["rejected_by"]) == ("rejected", "default-skip")
    assert f["history"][-1]["note"] == "default-skip: skip"
    assert [(c["key"], c["why"]) for c in _fu(led)["candidates"]] == [("F-001", "user-follow-up")]
    led.ok("close-round")
    _commit(led.repo, "a.py", "after the fix\n")
    led.round(_obj())  # a clean round: the loop is done
    err = led.fail("finish")
    assert err["keys"] == ["F-001"]
    _drop(led, "F-001", "not yet")
    assert _fu(led)["candidates"] == []


@pytest.mark.parametrize("needs_user", [False, True], ids=["plain", "with-a-question"])
def test_a_default_skip_keeps_the_users_rejection(led: Ledger, needs_user: bool) -> None:
    """QS-560 review F-005: a re-raise rejected by default does not erase the user's own rejection.

    The user rejects F-001 in round 1; round 2 re-raises it as a ``nice-to-have`` (with or without a
    question), which triage skips by default; a round 3 ``must-fix`` re-raise still reaches the user as
    a flip-flop instead of a new finding that triage would accept on its own.
    """
    led.round(_obj([_finding(severity="should-fix")]), {"F-001": ("rejected", "user")})
    _commit(led.repo, "a.py", "two\n")
    led.start()
    led.add(_obj([_finding(kind="FLIP-FLOP", ref="F-001", severity="nice-to-have", needs_user=needs_user or None)]))
    assert led.ok("triage")["applied"] == [
        {"id": "F-001", "bucket": "Nice-to-have", "to": "rejected", "by": "default-skip"}
    ]
    led.ok("close-round")
    _commit(led.repo, "b.py", "elsewhere\n")  # the default skip leaves a.py untouched
    led.start()
    added = led.add(_obj([_finding(kind="FLIP-FLOP", ref="F-001")]))
    assert added["findings"]["C-1"]["id"] == "F-001"
    out = led.ok("triage")
    assert out["applied"] == []
    assert [(u["id"], u["bucket"], u["recommended"]) for u in out["user"]] == [("F-001", "FLIP-FLOP", "skip")]


def test_followups_drops_a_challenged_follow_up_the_user_skips(led: Ledger) -> None:
    """The user's own later "skip" ends the follow-up (D2)."""
    _t_challenged_follow_up(False, severity="should-fix")(led)
    assert led.ok("triage")["user"][0]["bucket"] == "FLIP-FLOP"
    led.set("F-001", "rejected", "user")
    assert _fu(led)["candidates"] == []


def test_followups_lists_a_late_challenged_follow_up_once(led: Ledger) -> None:
    """A round 3 should-fix re-raise keeps its ``late-should-fix`` why (D3)."""
    _t_challenged_follow_up(False, empty=1, severity="should-fix")(led)
    led.ok("triage")
    assert [(c["key"], c["why"]) for c in _fu(led)["candidates"]] == [("F-001", "late-should-fix")]


@pytest.mark.parametrize(
    "args",
    [
        ["--to", "accepted", "--followup"],
        ["--to", "rejected", "--by", "verifier", "--followup"],
        ["--to", "rejected", "--by", "user", "--followup", "--note", "later"],
    ],
    ids=["accepted", "by-verifier", "with-note"],
)
def test_set_followup_needs_a_user_rejection(led: Ledger, args: list[str]) -> None:
    led.start()
    led.add(_obj([_finding(severity="should-fix", needs_user=True)]))
    err = led.fail("set", "--id", "F-001", *args)
    assert "--followup" in err["error"]
    assert led.finding("F-001")["state"] == "open"


def test_followups_excludes_unverified_stop(led: Ledger) -> None:
    """Findings fixed earlier but not re-verified (a stop on an unverified round) are not candidates."""
    _n_unchecked(led)
    led.ok("cap", "--decision", "finish")
    out = _fu(led)
    assert out["closed"] == {"round": 2, "note": None}
    assert out["candidates"] == []


def test_followups_excludes_skipped_nice_resolved(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding("C-1"), _finding("C-2", severity="nice-to-have"), _finding("C-3", title="user skip")]))
    led.set("F-003", "rejected", "user")
    led.ok("triage")  # F-001 accepted (Blocking), F-002 default-skipped (Nice-to-have)
    led.commit_ledger()
    _commit(led.repo, "a.py", "fix\n")
    led.round(_obj([], [_check("F-001")]))
    assert [led.finding(f)["state"] for f in ("F-001", "F-002", "F-003")] == ["resolved", "rejected", "rejected"]
    assert _fu(led)["candidates"] == []


def test_followups_a_round_after_the_stop_ends_unfixed_at_stop(led: Ledger) -> None:
    """A round recorded after a stop ends the stop's candidates — that loop fixes or re-checks them."""
    _accepting_rounds(led, 4)
    led.ok("cap", "--decision", "finish", "--note", "stop")
    led.commit_ledger()
    led.round(_obj([], [_check("F-004", "STILL-PRESENT")]), {"F-004": ("rejected", "user")}, "--force-full")
    out = _fu(led)
    assert led.data()["closed"]["round"] == 4 and out["closed"] is None
    assert out["candidates"] == []


def test_followups_no_rounds_closed_is_null(led: Ledger) -> None:
    led.write({"version": 1, "rounds": [], "findings": [], "closed": {"round": 0, "note": None}})
    assert _fu(led)["closed"] is None


def test_followups_late_should_fix_reads_the_latest_decision(led: Ledger) -> None:
    """A finding default-skipped late, then re-decided as a plain skip, is no longer a candidate."""
    _late(led)
    assert _keys(_fu(led)) == ["F-001"]
    data = led.data()
    history = data["findings"][0]["history"]
    history += [
        {"round": 4, "from": "rejected", "to": "open", "note": "challenged: x (C-1); previous: {}"},
        {"round": 4, "from": "open", "to": "rejected", "note": "default-skip: skip"},
    ]
    led.write(data)
    assert _fu(led)["candidates"] == []


# -- followups: the story's discoveries ------------------------------------------


def test_followups_lists_story_discoveries(led: Ledger) -> None:
    _story(led, _D1, _D2)
    out = _fu(led)
    assert out["candidates"] == [
        {
            "key": "D-1",
            "kind": "discovery",
            "why": "discovery",
            "title": "Retry on timeout",
            "line": "the poller in a.py:10 never retries",
            "blocked": False,
        },
        {
            "key": "D-2",
            "kind": "discovery",
            "why": "discovery",
            "title": "Fix the lock",
            "line": "b.py:3 races",
            "blocked": True,
        },
    ]


def test_followups_findings_first_then_discoveries_by_number(led: Ledger) -> None:
    _late(led)
    _story(led, _D2.replace("D-2", "D-10"), _D2)
    assert _keys(_fu(led)) == ["F-001", "D-2", "D-10"]


def test_followups_joins_a_wrapped_discovery(led: Ledger) -> None:
    _story(led, "- D-1 — Wrapped one — the text goes", "  on another line. Free.", _D2)
    out = _fu(led)
    assert _cand(out, "D-1")["line"] == "the text goes on another line"
    assert _keys(out) == ["D-1", "D-2"] and out["malformed"] == []


def test_followups_skips_struck_discovery(led: Ledger) -> None:
    _story(led, f"- ~~D-1 — Absorbed — c.py:1. Blocked by #{ISSUE}.~~ Absorbed: done in this PR.", _D2)
    out = _fu(led)
    assert _keys(out) == ["D-2"] and out["malformed"] == []


def test_followups_lists_malformed_discoveries(led: Ledger) -> None:
    no_tail = "- D-3 — No tail — c.py:1."
    other = "- D-4 — Other issue — c.py:2. Blocked by #99."
    dup = "- D-5 — Twice — c.py:3. Free."
    struck_dup = "- ~~D-1 — Reused number — c.py:4. Free.~~ Absorbed: x."
    wrapped = ["- D-6 — Wrapped", "  without a tail."]
    _story(led, _D2, no_tail, other, dup, dup.replace("Twice", "Again"), _D1, struck_dup, *wrapped)
    out = _fu(led)
    assert _keys(out) == ["D-2"]
    assert out["malformed"] == [no_tail, other, dup, dup.replace("Twice", "Again"), _D1, struck_dup, "\n".join(wrapped)]


def test_followups_fenced_heading_and_second_section(led: Ledger) -> None:
    """A heading quoted in a code fence is not the section; every real section is read."""
    text = (
        "# SMP-7\n\n```markdown\n### Found during implementation\n\n- D-7 — Example — in a fence. Free.\n```\n\n"
        "## Follow-ups\n\n### Found during implementation\n\n" + _D1 + "\n\n## Other\n\n"
        "### Found during implementation\n\n" + _D2 + "\n"
    )
    path = led.repo / STORY_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    out = _fu(led)
    assert (_keys(out), out["malformed"]) == (["D-1", "D-2"], [])


def test_followups_a_story_that_is_not_utf8_is_an_error_object(led: Ledger) -> None:
    _late(led)
    path = led.repo / STORY_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"### Found during implementation\n\n- D-1 \xff\n")
    assert "not valid UTF-8" in led.fail("followups")["error"]
    assert "not valid UTF-8" in led.fail("followup", "--keys", "F-001", "--drop", "x")["error"]


def test_followups_no_ledger_no_story(led: Ledger) -> None:
    assert _fu(led) == {"candidates": [], "malformed": [], "closed": None, "recorded": []}
    assert not led.path.exists()


@pytest.mark.parametrize(
    "followups",
    ["x", [1], [{"keys": ["F-001"]}], [{"keys": "F-001", "outcome": "filed"}], [{"keys": [1], "outcome": "dropped"}]],
)
def test_followups_malformed_record_list_exits_2(led: Ledger, followups: Any) -> None:
    led.write({"version": 1, "rounds": [], "findings": [], "followups": followups})
    assert led.fail("followups", code=2)["error"].startswith("corrupt ledger: followups")
    assert led.fail("followup", "--keys", "F-001", "--drop", "x", code=2)["error"].startswith(
        "corrupt ledger: followups"
    )


def test_followups_is_read_only(led: Ledger) -> None:
    _late(led)
    _story(led, _D1)
    _drop(led, "D-1")
    before = (led.path.read_bytes(), (led.repo / STORY_REL).read_bytes(), _git(led.repo, "status", "--porcelain"))
    _fu(led)
    after = (led.path.read_bytes(), (led.repo / STORY_REL).read_bytes(), _git(led.repo, "status", "--porcelain"))
    assert after == before


# -- followup: file a group as one linked issue ---------------------------------


def test_followup_files_a_group_as_one_linked_issue(led: Ledger, issues: FakeIssues) -> None:
    """One command: the issue is created as a sub-issue of the task, blocked by it, and recorded ``filed``."""
    _late(led)
    _story(led, _D1, _D2)
    out = _file(led, "F-001,D-1")
    assert issues.created == [
        {
            "title": "Fix the lock",
            "body": f"Follow-up of {SAMPLE_NAMES.ref(ISSUE)}\n\n{_BODY}",
            "labels": ["kind:bug", "target:product"],
            "parent": ISSUE,
            "blocked_by": [ISSUE],  # a finding builds on the task's unmerged change
        }
    ]
    record = {"keys": ["F-001", "D-1"], "outcome": "filed", "issue": 101, "title": "Fix the lock"}
    assert {k: out[k] for k in record} == record
    assert (out["status"], out["blocked"], out["duplicates"]) == ("created", True, [])
    assert led.data()["followups"] == [record]
    listed = _fu(led)
    assert _keys(listed) == ["D-2"] and listed["recorded"] == [record]


def test_followup_free_discovery_is_not_blocked_and_may_land_elsewhere(led: Ledger, issues: FakeIssues) -> None:
    _late(led)
    _story(led, _D1)
    out = _file(led, "D-1", "Retry", "--target", "factory", kind="feature")
    assert (issues.created[0]["blocked_by"], issues.created[0]["labels"]) == ([], ["kind:feature", "target:factory"])
    assert out["blocked"] is False


def test_followup_keeps_a_body_that_already_opens_with_the_marker(led: Ledger, issues: FakeIssues) -> None:
    _late(led)
    body = f"Follow-up of {SAMPLE_NAMES.ref(ISSUE)}\n\n## Why this exists\n\nx"
    led.ok("followup", "--keys", "F-001", "--title", "T", "--kind", "bug", stdin=body)
    assert issues.created[0]["body"] == body


def test_followup_adopts_the_issue_an_earlier_run_filed(led: Ledger, issues: FakeIssues) -> None:
    """A run that died after filing: the open issue with that title and opening line is adopted, not duplicated."""
    _late(led)
    opening = f"Follow-up of {SAMPLE_NAMES.ref(ISSUE)}\n\nbody"
    issues.exists(31, "Fix the lock", "Something else entirely")  # same title, not this task's follow-up
    issues.exists(32, "Fix the lock", opening, parent=99)  # another task's sub-issue
    issues.exists(40, "Fix the lock", opening, parent=ISSUE)
    issues.exists(35, "Fix the lock", opening)  # filed, not linked yet
    issues.exists(36, "Another title", opening)
    out = _file(led, "F-001")
    assert issues.created == []
    assert (out["issue"], out["status"], out["duplicates"]) == (35, "adopted", [40])
    assert issues.linked == [(35, ISSUE, [ISSUE])]
    assert led.data()["followups"][0]["issue"] == 35


@pytest.mark.parametrize("failure", ["refused", "raises"])
def test_followup_records_nothing_when_nothing_is_filed(led: Ledger, issues: FakeIssues, failure: str) -> None:
    """A failure leaves no record: the candidate is offered again."""
    _late(led)
    if failure == "refused":
        issues.create_answer = {"error": "Failed to create issue", "detail": "gh: nope"}
    else:
        led.monkeypatch.setattr(
            led.mod.issue_links, "read_open_issues", lambda: (_ for _ in ()).throw(OSError("no gh"))
        )
    before = led.path.read_bytes()
    err = led.fail("followup", "--keys", "F-001", "--title", "T", "--kind", "bug", stdin=_BODY)
    assert err["detail"] in ("gh: nope", "no gh")
    assert led.path.read_bytes() == before
    assert _keys(_fu(led)) == ["F-001"]


def test_followup_records_the_issue_when_only_a_link_failed(led: Ledger, issues: FakeIssues) -> None:
    _late(led)
    issues.link_status = "failed"
    out = _file(led, "F-001")
    assert led.data()["followups"][0]["issue"] == 101
    assert f"issue_links.py add --issue 101 --parent {ISSUE} --blocked-by {ISSUE}" in out["hint"]


def test_followup_iceberg_is_filed_alone_as_a_feature_of_the_task_area(led: Ledger, issues: FakeIssues) -> None:
    _late(led)
    _story(led, "- D-1 — Iceberg: rework the poller — a.py. Free.", _D2)
    assert (
        "on its own" in led.fail("followup", "--keys", "D-1,D-2", "--title", "T", "--kind", "bug", stdin=_BODY)["error"]
    )
    assert (
        "own area"
        in led.fail("followup", "--keys", "D-1", "--title", "T", "--kind", "bug", "--target", "factory", stdin=_BODY)[
            "error"
        ]
    )
    _file(led, "D-1", "Iceberg: rework the poller")
    assert issues.created[0]["labels"] == ["kind:feature", "target:product"]


def test_followup_a_finding_lands_in_the_task_area(led: Ledger, issues: FakeIssues) -> None:
    _late(led)
    err = led.fail("followup", "--keys", "F-001", "--title", "T", "--kind", "bug", "--target", "factory", stdin=_BODY)
    assert "own area" in err["error"] and issues.created == []


@pytest.mark.parametrize("args", [("--title", "T"), ("--kind", "bug"), ()])
def test_followup_needs_a_title_and_a_kind_or_a_drop(led: Ledger, issues: FakeIssues, args: tuple[str, ...]) -> None:
    _late(led)
    assert "--drop" in led.fail("followup", "--keys", "F-001", *args, stdin=_BODY)["error"]


def test_followup_needs_a_body(led: Ledger, issues: FakeIssues) -> None:
    _late(led)
    assert "stdin" in led.fail("followup", "--keys", "F-001", "--title", "T", "--kind", "bug", stdin=" \n")["error"]


# -- followup: drop a group -------------------------------------------------------


def test_followup_drop_is_remembered(led: Ledger) -> None:
    """A dropped candidate — "not yet" is one — is not offered again."""
    _late(led)
    _story(led, _D1, _D2)
    record = {"keys": ["F-001", "D-2"], "outcome": "dropped", "reason": "not yet"}
    assert _drop(led, "F-001, D-2") == record
    out = _fu(led)
    assert _keys(out) == ["D-1"] and out["recorded"] == [record]
    assert "--drop" in led.fail("followup", "--keys", "D-1", "--drop", " ")["error"]


@pytest.mark.parametrize("keys", ["F-999", "D-1", "X", "", "F-001,F-001"])
def test_followup_unknown_or_repeated_key_exits_1(led: Ledger, keys: str) -> None:
    _late(led)
    before = led.path.read_bytes()
    led.fail("followup", "--keys", keys, "--drop", "x")
    assert led.path.read_bytes() == before


def test_followup_a_recorded_key_is_final(led: Ledger, issues: FakeIssues) -> None:
    _late(led)
    _story(led, _D1)
    _drop(led, "F-001")
    assert "already has an outcome" in led.fail("followup", "--keys", "F-001,D-1", "--drop", "x")["error"]
    assert (
        "already has an outcome"
        in led.fail("followup", "--keys", "F-001", "--title", "T", "--kind", "bug", stdin=_BODY)["error"]
    )
    assert issues.created == []


def test_followup_needs_a_recorded_round(led: Ledger) -> None:
    assert "end of the review loop" in led.fail("followup", "--keys", "F-001", "--drop", "x")["error"]
    _late(led)
    _commit(led.repo, "a.py", "more\n")
    led.start()  # a later round, started and not recorded
    assert "end of the review loop" in led.fail("followup", "--keys", "F-001", "--drop", "x")["error"]


def test_followup_writes_only_the_ledger(led: Ledger) -> None:
    _late(led)
    _story(led, _D1)
    _git(led.repo, "add", "--", STORY_REL)
    _git(led.repo, "commit", "-q", "-m", "story")
    story = (led.repo / STORY_REL).read_bytes()
    _drop(led, "F-001,D-1")
    assert (led.repo / STORY_REL).read_bytes() == story
    assert _git(led.repo, "status", "--porcelain") == f"M {LEDGER_REL}"


# -- the loop with follow-up records ---------------------------------------------


def test_followup_records_keep_the_loop_done(led: Ledger) -> None:
    """Uncommitted records send ``next-round`` through ``triage`` once; they survive it."""
    _late(led)
    assert led.next()["action"] == "done"
    _drop(led, "F-001")
    assert led.next()["action"] == "triage"
    assert led.ok("triage") == {"round": 3, "applied": [], "user": [], "settled": []}
    assert led.ok("close-round")["committed"] is True
    assert led.next()["action"] == "done"
    assert led.data()["followups"][0]["outcome"] == "dropped"


def test_followup_records_after_a_stop_stay_done(led: Ledger) -> None:
    _accepting_rounds(led, 4)
    led.ok("cap", "--decision", "finish")
    led.commit_ledger()
    _drop(led, "F-004")
    assert led.next()["action"] == "done"


def test_followup_records_are_not_discarded_by_start_round(led: Ledger) -> None:
    _late(led)
    _drop(led, "F-001")
    err = led.fail("start-round", "--force-full")
    assert err["error"] == "round 3 is recorded but not committed"
    assert led.data()["followups"][0]["keys"] == ["F-001"]


@pytest.mark.parametrize("writer", ["triage", "cap"])
def test_followups_survive_triage_and_cap(led: Ledger, writer: str) -> None:
    """Every writer edits the loaded dict in place — the list survives."""
    records = [{"keys": ["F-009"], "outcome": "dropped", "reason": "not yet"}]
    if writer == "triage":
        led.start()
        led.add(_obj([_finding(severity="nice-to-have")]))
        led.write({**led.data(), "followups": records})
        assert led.ok("triage")["applied"]
    else:
        _accepting_rounds(led, 4)
        led.write({**led.data(), "followups": records})
        led.commit_ledger()
        led.ok("cap", "--decision", "extend")
    assert led.data()["followups"] == records


# -- finish -------------------------------------------------------------------------


def _pushes(led: Ledger) -> list[str]:
    """Stand in for ``git push`` and return the list its calls are recorded in."""
    pushed: list[str] = []
    led.monkeypatch.setattr(led.mod, "_push", lambda ctx: pushed.append(_head(led.repo)))
    return pushed


def test_finish_commits_pushes_and_posts_the_comment_once(led: Ledger, issues: FakeIssues) -> None:
    _late(led)
    _story(led, _D1)
    _git(led.repo, "add", "--", STORY_REL)
    _git(led.repo, "commit", "-q", "-m", "story")
    led.round(_obj())  # the story commit is reviewed (a clean delta round)
    pushed = _pushes(led)
    _file(led, "F-001")
    _drop(led, "D-1", "cosmetic")
    out = led.ok("finish")
    assert out == {"committed": True, "pushed": True, "comment": "posted", "malformed": [], "settled": []}
    assert _git(led.repo, "log", "-1", "--format=%s") == SAMPLE_NAMES.subject(ISSUE, "review ledger")
    assert pushed == [_head(led.repo)]  # pushed after the ledger commit
    (comment,) = led.gh.comments
    lines = comment["body"].splitlines()
    assert lines[0] == "Review loop: 4 round(s), 1 finding(s) — 0 fixed, 1 skipped."
    assert lines[1] == "Follow-ups: F-001 → #101; not filed: D-1 (cosmetic)."
    assert lines[3].startswith("| ID | Round |") and "| F-001 |" in lines[5]
    again = led.ok("finish")  # a resumed session
    assert (again["committed"], again["comment"]) == (False, "already there")
    assert len(led.gh.comments) == 1


def test_finish_refuses_while_a_candidate_has_no_outcome(led: Ledger) -> None:
    """The follow-up offer cannot be skipped."""
    _late(led)
    pushed = _pushes(led)
    err = led.fail("finish")
    assert err["keys"] == ["F-001"] and "followup" in err["hint"]
    assert pushed == [] and led.gh.comments == []


def test_finish_refuses_while_the_loop_is_not_done(led: Ledger) -> None:
    _n_fix_pending(led)
    pushed = _pushes(led)
    assert led.fail("finish")["action"] == "fix-then-review"
    assert pushed == [] and led.gh.comments == []


def test_finish_refuses_uncommitted_work(led: Ledger) -> None:
    led.round(_obj())
    _pushes(led)
    (led.repo / "new.py").write_text("x\n", encoding="utf-8")
    assert led.fail("finish")["files"] == ["new.py"]


def test_finish_after_a_stop_says_so_and_counts_what_is_left(led: Ledger) -> None:
    _accepting_rounds(led, 4)
    led.ok("cap", "--decision", "finish", "--note", "good enough")
    _pushes(led)
    _drop(led, "F-004")
    led.ok("finish")
    lines = led.gh.comments[0]["body"].splitlines()
    assert lines[0] == "Review loop: 4 round(s), 4 finding(s) — 3 fixed, 0 skipped, 1 accepted and not confirmed fixed."
    assert lines[2] == "Stopped by the user at round 4: good enough."
    assert led.ok("finish")["malformed"] == []


# ---------------------------------------------------------------------------
# QS-479 — the convergence brakes: check rounds (C1, C2, C8), the cap (C3,
# C4), a late round without a must-fix, and the QS-471 replay
# ---------------------------------------------------------------------------

# A copy of docs/stories/<prefix>-471.review_ledger.json as recorded: the replay is a harness test (QS-547).
QS471_LEDGER = HARNESS_TESTS / "data" / "recorded-471.review_ledger.json"
_DOC = "docs/x.md"
_TEMPLATE = "SPHarness/scripts/agent_templates/x.md.j2"
_PINNING_TEST = "SPHarness/tests/agents/test_x.py"


def _before_round(led: Ledger, n: int, *, accepted: bool) -> str:
    """Finished rounds 1 … ``n - 1``; the last one accepts F-001 (a ``must-fix``) or nothing. Its head."""
    _empty_rounds(led, n - 2)
    led.round(_obj([_finding()] if accepted else []), {"F-001": ("accepted", None)} if accepted else None)
    return str(led.data()["rounds"][-1]["head"])


# case → (round, the last round accepted a finding, paths changed since its head, flags, mode, reason)
_CHECK_CASES: dict[str, tuple[int, bool, tuple[str, ...], tuple[str, ...], str, str | None]] = {
    "text-only": (3, True, (_DOC, _TEMPLATE), (), "check", "text-only change"),
    # Review fix F-001 (reverses D5): the tests that pin text are code — a reviewer reads them.
    "pinning-test-is-code": (3, True, (_DOC, _PINNING_TEST), (), "delta", None),
    "doc-test-is-code": (3, True, (_TEMPLATE, "SPHarness/tests/docs/test_x.py"), (), "delta", None),
    "fixed-no-commit-pinning-test": (
        3,
        True,
        (_DOC, _PINNING_TEST),
        ("--fixed-no-commit",),
        "full",
        "fixed without a commit",
    ),
    "text-and-code": (3, True, (_DOC, _TEMPLATE, "a.py"), (), "delta", None),
    "other-test-is-code": (3, True, (_DOC, "SPHarness/tests/test_x.py"), (), "delta", None),
    "prefix-is-a-directory": (3, True, ("docs.py",), (), "delta", None),
    "nothing-accepted": (3, False, (_DOC,), (), "delta", None),
    "round-2": (2, True, (_DOC,), (), "full", None),
    "force-full": (3, True, (_DOC,), ("--force-full",), "full", "forced"),
    "round-4": (4, True, (_DOC,), (), "check", "text-only change"),
    "fixed-no-commit": (3, True, (), ("--fixed-no-commit",), "check", "fixed without a commit"),
    "fixed-no-commit-text": (3, True, (_DOC,), ("--fixed-no-commit",), "check", "fixed without a commit"),
    "fixed-no-commit-round-2": (2, True, (), ("--fixed-no-commit",), "full", "fixed without a commit"),
    "fixed-no-commit-code": (3, True, ("a.py",), ("--fixed-no-commit",), "full", "fixed without a commit"),
    "fixed-no-commit-force-full": (
        3,
        True,
        (),
        ("--fixed-no-commit", "--force-full"),
        "full",
        "fixed without a commit",
    ),
    "fixed-no-commit-nothing-accepted": (3, False, (), ("--fixed-no-commit",), "full", "fixed without a commit"),
}


@pytest.mark.parametrize("case", sorted(_CHECK_CASES))
def test_start_round_check_mode(led: Ledger, case: str) -> None:
    """AC-3: ``check`` only in round >= 3 — after a round that accepted a finding, on a text-only
    change (C2); or on a fix declared with no commit, under the conditions of C8."""
    n, accepted, paths, flags, mode, reason = _CHECK_CASES[case]
    last_head = _before_round(led, n, accepted=accepted)
    for path in paths:
        _commit(led.repo, path, "changed\n")
    out = led.start(*flags)
    assert (out["status"], out["round"], out["mode"], out["reason"]) == ("new", n, mode, reason)
    assert out["base"] == (None if mode == "full" else last_head)
    assert led.data()["rounds"][-1]["mode"] == mode  # a new value of the existing key (C1)
    if mode == "check":
        assert out["roster"] == []


def test_start_round_check_mode_redoes_an_interrupted_round(led: Ledger) -> None:
    """A ``--fixed-no-commit`` round 3 interrupted before ``add`` is redone as a check round."""
    last_head = _before_round(led, 3, accepted=True)
    assert led.start("--fixed-no-commit")["mode"] == "check"
    redo = led.start()  # the resumed session passes no flag
    assert (redo["discarded"], redo["round"], redo["mode"]) == (True, 3, "check")
    assert (redo["base"], redo["reason"], redo["roster"]) == (last_head, "fixed without a commit", [])


@pytest.mark.parametrize("flags", [(), ("--fixed-no-commit",)])
def test_start_round_check_mode_needs_a_linear_history(led: Ledger, flags: tuple[str, ...]) -> None:
    """A merge commit since the last head is a full round, text-only or not (C8, and the delta rule)."""
    _before_round(led, 3, accepted=True)
    _git(led.repo, "checkout", "-q", "-b", "side")
    _commit(led.repo, _DOC, "side\n")
    _git(led.repo, "checkout", "-q", BRANCH)
    _commit(led.repo, "docs/y.md", "main\n")
    _git(led.repo, "merge", "-q", "--no-ff", "-m", "merge side", "side")
    out = led.start(*flags)
    assert out["mode"] == "full"
    assert out["reason"] == ("fixed without a commit" if flags else "merge commit since base")


def test_text_only_reads_the_changed_paths(led: Ledger, mod: ModuleType) -> None:
    """C2: every changed path is text; a git error or no changed path is "not text-only"."""
    ctx = mod._Ctx(led.repo, ISSUE, PROTECTED)
    base = _head(led.repo)
    assert mod._text_only(ctx, base, base) is False  # no changed path
    assert mod._text_only(ctx, base, base, empty=True) is True  # C8: nothing changed counts as text
    assert mod._text_only(ctx, "0" * 40, base) is False  # git cannot tell
    assert mod._text_only(ctx, "0" * 40, base, empty=True) is False
    doc = _commit(led.repo, "docs/é x.md", "text\n")  # a path git would quote
    assert mod._text_only(ctx, base, doc) is True
    assert mod.TEXT_PREFIXES == (
        "docs/",
        "SPHarness/docs/",
        "SPHarness/scripts/agent_templates/",
    )  # review fix F-001: no test folder
    assert mod._text_only(ctx, doc, _commit(led.repo, _PINNING_TEST, "assert True\n")) is False
    doc = _head(led.repo)
    _commit(led.repo, LEDGER_REL, "{}\n")  # the ledger is excluded, here as everywhere
    assert mod._text_only(ctx, doc, _head(led.repo)) is False
    assert mod._text_only(ctx, base, _commit(led.repo, "a.py", "code\n")) is False
    _git(led.repo, "mv", "a.py", "docs/a.md")  # a rename out of the code is a code change
    _git(led.repo, "commit", "-q", "-m", "rename")
    assert mod._text_only(ctx, doc, _head(led.repo)) is False


def test_text_only_counts_the_imported_page_as_code(led: Ledger, mod: ModuleType) -> None:
    """QS-546 AC-13: ``SPHarness/docs/method.md``, the method page, is code; other docs stay text."""
    ctx = mod._Ctx(led.repo, ISSUE, PROTECTED)
    assert mod.CODE_UNDER_TEXT == ("SPHarness/docs/method.md",)
    base = _head(led.repo)
    method = _commit(led.repo, "SPHarness/docs/method.md", "the method\n")
    assert mod._text_only(ctx, base, method) is False  # the page alone
    both = _commit(led.repo, "SPHarness/docs/rules.md", "the rules\n")
    assert mod._text_only(ctx, base, both) is False  # the page with another doc
    assert mod._text_only(ctx, method, both) is True  # another doc alone
    assert mod._text_only(ctx, both, _commit(led.repo, "SPHarness/docs/method.md.bak", "x\n")) is True  # exact path


def test_check_round_reopens_a_fix_that_did_not_land(led: Ledger) -> None:
    """AC-3: a check round is a round like any other — ``STILL-PRESENT`` reopens the finding."""
    _before_round(led, 3, accepted=True)
    _commit(led.repo, _DOC, "the fix\n")
    assert led.start()["mode"] == "check"
    out = led.add(_obj([], [_check("F-001", "STILL-PRESENT")]))
    assert out == {"findings": {}, "checks": {"F-001": "reopened"}}
    assert led.finding("F-001")["state"] == "open"
    assert led.ok("triage")["applied"] == [{"id": "F-001", "bucket": "Blocking", "to": "accepted", "by": "auto"}]
    assert led.finding("F-001")["decided_round"] == 3
    led.ok("close-round")
    led.commit_ledger()
    assert led.next()["action"] == "fix-then-review"
    _commit(led.repo, _DOC, "the fix, again\n")
    again = led.start()  # accepted again in round 3: a check round can follow a check round
    assert (again["round"], again["mode"]) == (4, "check")
    led.add(_obj([], [_check("F-001")]))
    led.commit_ledger()
    assert led.next()["action"] == "done"


@pytest.mark.parametrize("verified", [True, False])
def test_late_round_without_must_fix_ends_the_loop(led: Ledger, verified: bool) -> None:
    """AC-2: in round >= 3, a round with no ``must-fix`` asks nothing, whatever its findings carry.

    Round 2 accepts a fix (F-001) and the user rejects F-002. Round 3 then reports a question, a
    flip-flop, a challenge — or, unverified, a ``should-fix``: none reaches the user.
    """
    _empty_rounds(led, 1)
    led.round(_obj([_finding("C-1"), _finding("C-2")]), {"F-001": ("accepted", None), "F-002": ("rejected", "user")})
    _commit(led.repo, "a.py", "the fix\n")
    assert led.start()["round"] == 3
    if verified:
        led.add(
            _obj(
                [
                    _finding("C-1", severity="should-fix", needs_user=True, note="A or B"),
                    _finding("C-2", severity="nice-to-have", needs_user=True, note="A or B"),
                    _finding("C-3", severity="should-fix", kind="FLIP-FLOP", ref="F-001"),
                    _finding("C-4", severity="should-fix", kind="FLIP-FLOP", ref="F-002"),
                ],
                [_check("F-001")],
            )
        )
    else:
        led.add(_obj([_unverified(severity="should-fix")], mode="fallback"))
    out = led.ok("triage")
    assert out["user"] == []
    assert {a["bucket"] for a in out["applied"]} <= {"Late should-fix", "Nice-to-have"}
    assert all(a["to"] == "rejected" for a in out["applied"])
    led.ok("close-round")
    led.commit_ledger()
    nxt = led.next()
    if verified:
        assert (nxt["action"], nxt["round"], nxt["fix"], nxt["unchecked"]) == ("done", 3, [], [])
        assert _keys(_fu(led)) == ["F-002", "F-003", "F-005"]  # the should-fix ones are follow-ups (D8)
    else:
        # D12: a fix never checked does not pass in silence.
        assert (nxt["action"], nxt["reason"], nxt["unchecked"]) == ("ask-user", "unverified", ["F-001"])
        assert _keys(_fu(led)) == ["F-003"]  # D14


def test_replay_qs471_ends_at_round_3(led: Ledger) -> None:
    """AC-1: the QS-471 loop (8 rounds, 35 findings, no ``must-fix``) replayed under the new rules.

    Each recorded round is given back as it was reported — its findings as ``NEW``, with their
    stored grading — and every question is answered with its ``recommended`` option.
    """
    recorded = json.loads(QS471_LEDGER.read_text(encoding="utf-8"))
    assert (len(recorded["rounds"]), len(recorded["findings"])) == (8, 35)
    nxt: dict[str, Any] = {}
    for rnd in recorded["rounds"]:
        assert led.start()["round"] == rnd["n"]
        reported = sorted((f for f in recorded["findings"] if f["round"] == rnd["n"]), key=lambda f: f["id"])
        findings = [
            _finding(
                f"C-{i}",
                source=f["source"],
                severity=f["reported_severity"],
                graded=f["severity"],
                where=f["where"],
                title=f["title"],
                verdict=f["verdict"],
                evidence=f["evidence"],
                reproduces_when=f["reproduces_when"],
                note=f["note"],
                needs_user=f["needs_user"],
            )
            for i, f in enumerate(reported, start=1)
        ]
        held = [f["id"] for f in led.data()["findings"] if f["state"] == "accepted"]
        checks = [_check(fid, "STILL-PRESENT" if rnd["effects"].get(fid) == "reopened" else "RESOLVED") for fid in held]
        added = led.add(_obj(findings, checks))
        assert [res["id"] for res in added["findings"].values()] == [f["id"] for f in reported]
        for ask in led.ok("triage")["user"]:
            if ask["recommended"] == "fix":
                led.set(ask["id"], "accepted")
            else:
                led.set(ask["id"], "rejected", "user")
        led.ok("close-round")
        led.commit_ledger()
        nxt = led.next()
        if nxt["action"] == "done":
            break
        assert nxt["action"] == "fix-then-review", nxt
        _commit(led.repo, "a.py", f"fix of round {rnd['n']}\n")
    assert (nxt["action"], nxt["round"], nxt["max"]) == ("done", 3, 4)
    assert nxt["tally"] == [
        {"round": 1, "findings": 13, "must_fix": 0},
        {"round": 2, "findings": 6, "must_fix": 0},
        {"round": 3, "findings": 3, "must_fix": 0},
    ]
    assert [r["mode"] for r in led.data()["rounds"]] == ["full", "full", "delta"]
    late = [c["key"] for c in _fu(led)["candidates"] if c["why"] == "late-should-fix"]
    assert late == ["F-014", "F-015", "F-020"]
    assert led.finding("F-018")["rejected_by"] == "default-skip"  # a nice-to-have question is not asked (QS-560)
    assert [led.finding(fid)["state"] for fid in ("F-021", "F-022")] == ["rejected", "rejected"]  # never asked (D6)


PROTECTED = frozenset({"main", "master", SAMPLE_BASE})


def test_the_loop_refuses_the_default_branch(led: Ledger, mod: ModuleType) -> None:
    """The loop commits and pushes its branch: it never runs on `main`."""
    _git(led.repo, "checkout", "-q", "-b", "main")
    with pytest.raises(mod.LedgerError) as exc:
        mod._branch(mod._Ctx(led.repo, ISSUE, PROTECTED))
    assert exc.value.code == 1
    assert "main" in exc.value.payload["error"]


@pytest.mark.parametrize("branch", ["master", "beta-test"])
def test_the_loop_refuses_every_protected_branch(led: Ledger, mod: ModuleType, branch: str) -> None:
    """QS-540 AC-2: ``main``, ``master`` and the setting's base (``beta-test`` here)."""
    _git(led.repo, "checkout", "-q", "-b", branch)
    with pytest.raises(mod.LedgerError) as exc:
        mod._branch(mod._Ctx(led.repo, ISSUE, protected=frozenset({"main", "master", "beta-test"})))
    assert branch in exc.value.payload["error"]


def test_the_context_needs_its_protected_branches(mod: ModuleType, tmp_path: Path) -> None:
    """Review F-010: no default — a context always carries the setting's base."""
    with pytest.raises(TypeError):
        mod._Ctx(tmp_path, ISSUE)


@pytest.mark.real_task_base
def test_the_main_reads_the_setting(
    led: Ledger, mod: ModuleType, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """QS-540: the ledger's main protects the setting of the main checkout."""
    from SPHarness.tests.conftest import write_settings

    write_settings(led.repo, {"base_branch": "beta-test"})
    monkeypatch.setitem(mod._COMMANDS, "show", lambda ctx, args: {"protected": sorted(ctx.protected)})
    assert mod.main(["show", "--issue", str(ISSUE), "--root", str(led.repo)]) == 0
    assert json.loads(capsys.readouterr().out) == {"protected": ["beta-test", "main", "master"]}


@pytest.mark.real_task_base
def test_a_bad_setting_stops_the_ledger(led: Ledger, mod: ModuleType, capsys: pytest.CaptureFixture[str]) -> None:
    """QS-540 AC-6: exit 2, ``bad project settings`` naming the file."""
    from SPHarness.tests.conftest import write_settings

    path = write_settings(led.repo, {"base_branch": "a..b"})
    with pytest.raises(SystemExit) as exc:
        mod.main(["next-round", "--issue", str(ISSUE), "--root", str(led.repo)])
    assert exc.value.code == 2
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "bad project settings"
    assert out["detail"].startswith(str(path))


# ---------------------------------------------------------------------------
# QS-521 AC-5 — another prefix names the ledger and its commits
# ---------------------------------------------------------------------------


@pytest.mark.real_task_names
def test_another_prefix_names_the_ledger_and_its_commits(
    mod: ModuleType, _repo: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from SPHarness.tests.test_task_names import leaked_prefixes

    _git(_repo, "checkout", "-q", "-b", "ZZ_7")
    _commit(_repo, ".sph/settings.json", json.dumps({"project_prefix": "ZZ"}))
    monkeypatch.chdir(_repo.parent)  # --root names the repository, not the current directory
    led = Ledger(mod, _repo, capsys, monkeypatch)
    started = led.start()
    led.add(_obj([]))
    led.ok("close-round")
    assert (_repo / "docs" / "stories" / "ZZ-7.review_ledger.json").is_file()
    assert not (_repo / LEDGER_REL).exists()
    assert _git(_repo, "log", "-1", "--format=%s").startswith("ZZ-7:")
    assert leaked_prefixes(json.dumps(started), exempt=True) == []


# ---------------------------------------------------------------------------
# QS-572 — the lane in the ledger, and the factory code-review loop
# ---------------------------------------------------------------------------

_FACTORY = {"kind": "feature", "target": "factory", "lane": "feature-factory"}


def _factory(led: Ledger) -> None:
    """The task is a factory one: round 1 reads it from the labels and records it."""
    led.monkeypatch.setattr(led.mod, "_task_axes", lambda issue: dict(_FACTORY))


def _labels_unread(led: Ledger) -> None:
    def unread(issue: int) -> dict[str, str]:
        raise AssertionError("the labels are read once, at round 1")

    led.monkeypatch.setattr(led.mod, "_task_axes", unread)


def _f_should_fix_round_1(led: Ledger) -> None:
    """Factory round 1 accepted a should-fix only (F-001)."""
    _factory(led)
    led.round(_obj([_finding(severity="should-fix")]), {"F-001": ("accepted", None)})


def _f_must_fix_round_1(led: Ledger, *should: str) -> None:
    """Factory round 1 accepted the must-fix F-001 (and the should-fix ``should`` keys), then the fix is committed."""
    _factory(led)
    findings = [_finding()] + [_finding(key, severity="should-fix") for key in should]
    decisions = {f"F-{i:03d}": ("accepted", None) for i in range(1, len(findings) + 1)}
    led.round(_obj(findings), decisions)
    _commit(led.repo, "a.py", "the fix\n")


def test_start_round_records_the_lane_at_round_1(led: Ledger) -> None:
    """QS-572 AC-2 — the lane is read from the labels once, and recorded."""
    _factory(led)
    led.start()
    assert led.data()["lane"] == "feature-factory"
    led.add(_obj([_finding()]))
    led.set("F-001", "accepted")
    led.ok("close-round")
    _commit(led.repo, "a.py", "fix\n")
    _labels_unread(led)
    assert led.start()["roster"] == []  # round 2 reads the recorded lane: a factory check round


def test_a_ledger_without_a_lane_runs_the_product_loop(led: Ledger) -> None:
    """QS-572 AC-2 — an in-flight ledger (no ``lane``) keeps today's loop, its roster read from the labels."""
    _factory(led)
    led.round(_obj([_finding(severity="should-fix")]), {"F-001": ("accepted", None)})
    data = led.data()
    del data["lane"]
    led.write(data)
    led.commit_ledger()
    assert led.next()["action"] == "fix-then-review"
    _commit(led.repo, "a.py", "fix\n")
    out = led.start()
    assert (out["mode"], out["roster"]) == ("full", [_EDGE, _CORRECT, _ACCEPT])
    assert "lane" not in led.data()


def test_factory_round_1_with_should_fix_only_ends_with_an_unreviewed_fix(led: Ledger, issues: FakeIssues) -> None:
    """QS-572 AC-3 — fix-then-finish, then ``cap --decision fixed``, then done; no follow-up candidate."""
    _f_should_fix_round_1(led)
    out = led.next()
    assert (out["action"], out["fix"], out["max"]) == ("fix-then-finish", ["F-001"], 2)
    assert [f["id"] for f in out["findings"]] == ["F-001"]
    _commit(led.repo, "a.py", "the fix\n")
    assert led.next()["action"] == "fix-then-finish"  # a committed fix opens no round
    assert led.ok("cap", "--decision", "fixed") == {
        "decision": "fixed",
        "closed": {"round": 1, "note": None, "decision": "fixed"},
    }
    assert led.next()["action"] == "done"
    assert _fu(led)["candidates"] == []
    pushed = _pushes(led)
    led.ok("finish")
    assert pushed and "not reviewed" in led.gh.comments[0]["body"].splitlines()[2]


def test_factory_round_1_must_fix_leads_to_a_check_round(led: Ledger) -> None:
    """QS-572 AC-3 — round 2 is a check round (no reviewer), whatever the fix touched."""
    _f_must_fix_round_1(led)
    assert led.next()["action"] == "review"
    out = led.start()
    assert (out["round"], out["mode"], out["roster"], out["brief"]) == (2, "check", [], None)
    assert out["reason"]


def test_factory_fix_without_a_commit_is_a_check_round(led: Ledger) -> None:
    _factory(led)
    led.round(_obj([_finding()]), {"F-001": ("accepted", None)})
    assert led.next()["action"] == "fix-then-review"
    out = led.start("--fixed-no-commit")
    assert (out["round"], out["mode"], out["roster"]) == (2, "check", [])


def test_factory_round_2_resolved_is_done(led: Ledger) -> None:
    _f_must_fix_round_1(led)
    led.round(_obj([], [_check("F-001")]))
    assert led.next()["action"] == "done"


def test_factory_round_2_still_present_must_fix_asks_the_cap(led: Ledger) -> None:
    """QS-572 D2 — "fix, no further review" or "leave as a follow-up"; never a round 3."""
    _f_must_fix_round_1(led)
    led.round(_obj([], [_check("F-001", "STILL-PRESENT")]), {"F-001": ("accepted", None)})
    out = led.next()
    assert (out["action"], out["reason"], out["max"], out["fix"]) == ("ask-user", "cap", 2, ["F-001"])
    question = out["question"]
    assert question["text"] == "Round 2 is the last review of a factory task: F-001 (a title) still to fix."
    assert [o["label"] for o in question["options"]] == ["fix, no further review", "leave as a follow-up"]
    assert "cap --issue 7 --decision fixed" in question["options"][0]["then"]
    assert "cap --issue 7 --decision finish" in question["options"][1]["then"]
    assert "factory" in led.fail("cap", "--decision", "extend")["error"]
    _commit(led.repo, "a.py", "fixed again\n")
    assert led.next()["action"] == "ask-user"  # no review of the late fix
    led.ok("cap", "--decision", "fixed")
    assert led.next()["action"] == "done"
    assert _fu(led)["candidates"] == []


def test_factory_cap_left_as_a_follow_up(led: Ledger) -> None:
    _f_must_fix_round_1(led)
    led.round(_obj([], [_check("F-001", "STILL-PRESENT")]), {"F-001": ("accepted", None)})
    led.ok("cap", "--decision", "finish")
    assert led.next()["action"] == "done"
    assert [(c["key"], c["why"]) for c in _fu(led)["candidates"]] == [("F-001", "unfixed-at-stop")]


def test_factory_round_2_still_present_should_fix_is_fixed_then_finished(led: Ledger) -> None:
    """A should-fix left after the check is fixed with no further review."""
    _f_must_fix_round_1(led, "C-2")
    led.round(
        _obj([], [_check("F-001"), _check("F-002", "STILL-PRESENT")]),
        {"F-002": ("accepted", None)},
    )
    out = led.next()
    assert (out["action"], out["fix"]) == ("fix-then-finish", ["F-002"])


@pytest.mark.parametrize(("decision", "candidates"), [("fixed", []), ("finish", ["F-001"])])
def test_factory_unverified_check_asks_without_a_rerun(led: Ledger, decision: str, candidates: list[str]) -> None:
    _f_must_fix_round_1(led)
    led.round(_obj(mode="fallback"))
    out = led.next()
    assert (out["action"], out["reason"], out["unchecked"]) == ("ask-user", "unverified", ["F-001"])
    labels = [o["label"] for o in out["question"]["options"]]
    assert labels == ["keep the fixes unchecked", "leave as a follow-up"]
    assert "cap --issue 7 --decision fixed" in out["question"]["options"][0]["then"]
    led.ok("cap", "--decision", decision)
    assert led.next()["action"] == "done"
    assert [c["key"] for c in _fu(led)["candidates"]] == candidates


@pytest.mark.parametrize("rounds", [1, 2])
def test_factory_code_after_a_clean_round_is_done(led: Ledger, rounds: int) -> None:
    """QS-572 D14 — CI judges code committed after the last review."""
    if rounds == 1:
        _factory(led)
        led.round(_obj())
    else:
        _f_must_fix_round_1(led)
        led.round(_obj([], [_check("F-001")]))
    _commit(led.repo, "a.py", "landed after the review\n")
    assert led.next()["action"] == "done"


@pytest.mark.parametrize("flags", [(), ("--force-full",)])
def test_factory_refuses_a_round_2_without_a_must_fix(led: Ledger, flags: tuple[str, ...]) -> None:
    _f_should_fix_round_1(led)
    _commit(led.repo, "a.py", "the fix\n")
    before = led.path.read_bytes()
    err = led.fail("start-round", *flags)
    assert "must-fix" in err["error"] and err["hint"]
    assert led.path.read_bytes() == before


def test_factory_refuses_a_round_3(led: Ledger) -> None:
    _f_must_fix_round_1(led)
    led.round(_obj([], [_check("F-001")]))
    _commit(led.repo, "a.py", "more\n")
    err = led.fail("start-round", "--force-full")
    assert "round 3" in err["error"] and err["hint"]


def test_cap_fixed_is_refused_in_a_product_lane(led: Ledger) -> None:
    _accepting_rounds(led, 4)
    before = led.path.read_bytes()
    assert "factory" in led.fail("cap", "--decision", "fixed")["error"]
    assert led.path.read_bytes() == before


def test_cap_fixed_is_refused_on_a_dirty_worktree(led: Ledger) -> None:
    _f_should_fix_round_1(led)
    (led.repo / "a.py").write_text("half a fix\n", encoding="utf-8")
    before = led.path.read_bytes()
    assert led.fail("cap", "--decision", "fixed")["files"] == ["a.py"]
    assert led.path.read_bytes() == before


@pytest.mark.parametrize("decision", ["fixed", "finish"])
def test_factory_cap_requires_its_question(led: Ledger, decision: str) -> None:
    """``fixed`` answers fix-then-finish or a question, ``finish`` a question only."""
    _factory(led)
    led.round(_obj([_finding()]), {"F-001": ("accepted", None)})  # fix-then-review: round 2 is due
    assert led.fail("cap", "--decision", decision)["action"] == "fix-then-review"


def test_accepted_must_fix_is_one_rule(mod: ModuleType) -> None:
    """QS-572 review F-008: next-round and start-round read "round n accepted a must-fix" from one helper."""
    data = {
        "findings": [
            {"state": "accepted", "decided_round": 1, "severity": "should-fix"},
            {"state": "rejected", "decided_round": 1, "severity": "must-fix"},
            {"state": "accepted", "decided_round": 2, "severity": "must-fix"},
        ]
    }
    assert not mod._accepted_must_fix(data, 1)
    assert mod._accepted_must_fix(data, 2)


# ---------------------------------------------------------------------------
# QS-600 — the settled list: what the verifier settled without asking, and
# the user's change of one until the merge
# ---------------------------------------------------------------------------

_CHOICE = "(a) narrow the code, rather than (b) reword the contract"


def _settled(key: str = "C-1", severity: str = "should-fix", **kw: Any) -> dict[str, Any]:
    return _finding(key, severity=severity, settled=True, note=kw.pop("note", _CHOICE), **kw)


def _listed(fid: str, note: str = _CHOICE) -> dict[str, str]:
    return {"id": fid, "title": "a title", "where": "a.py:1", "note": note}


def _triaged(led: Ledger, obj: dict[str, Any]) -> dict[str, Any]:
    """start-round → add → triage → close-round, as the agent does when the user is asked nothing."""
    led.start()
    led.add(obj)
    out = led.ok("triage")
    led.ok("close-round")
    return out


def _closed_factory_loop(led: Ledger) -> None:
    """A factory loop over: round 1 settled F-001, its fix is committed, ``cap --decision fixed``, ``finish``."""
    _factory(led)
    _triaged(led, _obj([_settled()]))
    _commit(led.repo, "a.py", "the fix\n")
    led.ok("cap", "--decision", "fixed")
    led.ok("finish")


def test_triage_lists_the_settled_findings_it_accepts(led: Ledger) -> None:
    """AC-5 — with the note, again on a second run; never a nice-to-have, nor a finding that settles nothing."""
    led.start()
    led.add(_obj([_settled("C-1"), _finding("C-2"), _settled("C-3", "nice-to-have"), _settled("C-4", "must-fix")]))
    assert led.ok("triage")["settled"] == [_listed("F-001"), _listed("F-004")]
    assert led.ok("triage")["settled"] == [_listed("F-001"), _listed("F-004")]
    led.ok("close-round")
    assert led.ok("triage")["settled"] == [_listed("F-001"), _listed("F-004")]


def test_triage_does_not_list_a_settled_should_fix_of_round_3(led: Ledger) -> None:
    """AC-5 — nothing is fixed, so nothing was chosen for the user."""
    _empty_rounds(led, 2)
    assert _triaged(led, _obj([_settled()]))["settled"] == []


def test_triage_lists_only_its_round_and_finish_every_round(led: Ledger, issues: FakeIssues) -> None:
    """AC-5 — ``finish`` lists the findings of the whole ledger, the resolved ones included."""
    _triaged(led, _obj([_settled(note="first")]))
    _commit(led.repo, "a.py", "two\n")
    second = _obj([_settled(note="second"), _settled("C-2", note="third")], [_check("F-001")])
    assert _triaged(led, second)["settled"] == [_listed("F-002", "second"), _listed("F-003", "third")]
    _commit(led.repo, "a.py", "three\n")
    _triaged(led, _obj([], [_check("F-002"), _check("F-003")]))
    _pushes(led)
    everything = [_listed("F-001", "first"), _listed("F-002", "second"), _listed("F-003", "third")]
    assert led.ok("finish")["settled"] == everything
    assert led.ok("finish")["settled"] == everything
    led.set("F-002", "rejected", "user")
    led.ok("close-round")
    assert led.ok("finish")["settled"] == [everything[0], everything[2]]


@pytest.mark.parametrize("moment", ["before close-round", "after close-round", "resolved", "closed loop"])
@pytest.mark.parametrize("answer", ["another option", "skip", "follow-up"])
def test_set_changes_a_settled_finding(led: Ledger, moment: str, answer: str) -> None:
    """AC-6 — the user changes what was settled for them, at any moment until the merge."""
    _pushes(led)
    n, before = 1, "accepted"
    if moment == "before close-round":
        led.start()
        led.add(_obj([_settled()]))
        led.ok("triage")
    elif moment == "closed loop":
        _closed_factory_loop(led)
    else:
        _triaged(led, _obj([_settled()]))
    if moment == "resolved":
        _commit(led.repo, "a.py", "two\n")
        _triaged(led, _obj([], [_check("F-001")]))
        n, before = 2, "resolved"
    closed = led.data().get("closed")
    args = {
        "another option": ["--to", "accepted", "--note", "(b) reword the contract"],
        "skip": ["--to", "rejected", "--by", "user", "--note", "(c) leave it"],
        "follow-up": ["--to", "rejected", "--by", "user", "--followup"],
    }[answer]
    out = led.ok("set", "--id", "F-001", *args)
    to = args[1]
    assert out == {"id": "F-001", "state": to, "superseded": None}
    f = led.finding("F-001")
    assert (f["state"], f["rejected_by"], f["decided_round"]) == (to, "user" if to == "rejected" else None, n)
    reopened, decided = f["history"][-2:]
    assert (reopened["round"], reopened["from"], reopened["to"]) == (n, before, "open")
    assert reopened["note"].startswith("reopened by the user")
    assert (decided["from"], decided["to"]) == ("open", to)
    if answer == "follow-up":
        assert (f["note"], decided["note"]) == (_CHOICE, "user: left for a follow-up")
    else:
        assert (f["note"], decided["note"]) == (args[-1], f"user: {args[-1]}")
        assert _CHOICE in reopened["note"]
    assert led.data().get("closed") == closed
    assert led.ok("triage")["settled"] == []


def test_set_changes_a_settled_finding_as_often_as_the_user_wants(led: Ledger) -> None:
    """Review F-004 — until the merge, on a closed loop too: skip, then the fix back, then the other option."""
    _pushes(led)
    _closed_factory_loop(led)
    led.set("F-001", "rejected", "user")
    led.ok("close-round")
    led.set("F-001", "accepted", note="(a) after all")
    led.ok("close-round")
    led.set("F-001", "accepted", note="(b) in the end")
    f = led.finding("F-001")
    assert (f["state"], f["note"]) == ("accepted", "(b) in the end")
    steps = [h["note"].partition(";")[0] for h in f["history"][2:]]
    reopened = "reopened by the user"
    assert steps == [reopened, "user: skip", reopened, "user: (a) after all", reopened, "user: (b) in the end"]
    led.ok("close-round")
    assert led.next()["action"] == "done"
    assert led.ok("finish")["settled"] == []


def test_a_finding_the_user_changed_never_comes_back_in_the_list(led: Ledger) -> None:
    """Review F-002 — its new fix did not land: accepted again by default, it is still the user's choice."""
    _triaged(led, _obj([_settled()]))
    led.set("F-001", "accepted", note="(b) reword the contract")
    _commit(led.repo, "a.py", "half of it\n")
    led.ok("close-round")
    out = _triaged(led, _obj([], [_check("F-001", "STILL-PRESENT")]))
    assert (out["applied"][0]["by"], out["settled"]) == ("auto", [])
    led.set("F-001", "rejected", "user")  # still the user's to change
    assert led.finding("F-001")["state"] == "rejected"


def test_a_user_decision_on_an_open_settled_finding_keeps_it_out_of_the_list(led: Ledger) -> None:
    """Review F-002 — the same when the user decided it before any default did."""
    led.start()
    led.add(_obj([_settled(needs_user=True)]))
    led.set("F-001", "accepted")
    led.ok("close-round")
    _commit(led.repo, "a.py", "half of it\n")
    led.start()
    led.add(_obj([], [_check("F-001", "STILL-PRESENT")]))
    data = led.data()
    data["findings"][0]["needs_user"] = False
    led.write(data)
    assert led.ok("triage")["settled"] == []


@pytest.mark.parametrize("factory", [True, False])
def test_a_change_after_the_user_stopped_the_loop_is_no_follow_up(led: Ledger, factory: bool) -> None:
    """Review F-001 — the change is committed, so only what the stop left unfixed is a candidate."""
    _pushes(led)
    if factory:
        _factory(led)
    _triaged(led, _obj([_settled(), _finding("C-2")]))
    _commit(led.repo, "a.py", "two\n")
    _triaged(led, _obj([], [_check("F-001"), _check("F-002", "STILL-PRESENT")]))
    if not factory:
        for text in ("three\n", "four\n"):
            _commit(led.repo, "a.py", text)
            _triaged(led, _obj([], [_check("F-002", "STILL-PRESENT")]))
    led.ok("cap", "--decision", "finish")
    _drop(led, "F-002")
    led.ok("finish")
    led.set("F-001", "accepted", note="(b) reword the contract")
    _commit(led.repo, "a.py", "the other way\n")
    led.ok("close-round")
    assert led.next()["action"] == "done"
    assert _fu(led)["candidates"] == []
    assert led.ok("finish")["comment"] == "already there"


def test_a_change_whose_fix_did_not_land_is_left_behind_by_a_stop(led: Ledger) -> None:
    """Review F-001 — the check reopened it after the user's change: at the stop it is unfixed like any other."""
    _factory(led)
    _triaged(led, _obj([_settled(severity="must-fix")]))
    led.set("F-001", "accepted", note="(b) reword the contract")
    _commit(led.repo, "a.py", "half of it\n")
    led.ok("close-round")
    _triaged(led, _obj([], [_check("F-001", "STILL-PRESENT")]))
    led.ok("cap", "--decision", "finish")
    assert [(c["key"], c["why"]) for c in _fu(led)["candidates"]] == [("F-001", "unfixed-at-stop")]


def test_finish_does_not_list_a_settled_finding_skipped_by_default(led: Ledger) -> None:
    """AC-5, review F-007 — a nice-to-have, and a should-fix of round 3: nothing was fixed."""
    _empty_rounds(led, 2)
    _triaged(led, _obj([_settled(), _settled("C-2", "nice-to-have")]))
    _drop(led, "F-001")
    _pushes(led)
    assert led.ok("finish")["settled"] == []


@pytest.mark.parametrize("committed", [True, False])
def test_set_refuses_a_default_fix_that_settled_nothing(led: Ledger, committed: bool) -> None:
    """AC-6 — an ordinary defect fixed by default is no choice to reopen."""
    led.start()
    led.add(_obj([_finding()]))
    led.ok("triage")
    if committed:
        led.ok("close-round")
    before = led.path.read_text(encoding="utf-8")
    led.fail("set", "--id", "F-001", "--to", "rejected", "--by", "user")
    assert led.path.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("args", [["--to", "rejected"], ["--to", "accepted", "--followup"]])
def test_set_refusals_leave_a_settled_finding_as_it_is(led: Ledger, args: list[str]) -> None:
    _triaged(led, _obj([_settled()]))
    led.fail("set", "--id", "F-001", *args)
    assert led.finding("F-001")["state"] == "accepted"
    assert _git(led.repo, "status", "--porcelain") == ""


def test_set_on_a_settled_finding_waits_for_the_started_round(led: Ledger) -> None:
    """A started round with no findings recorded: the decision would be lost if the round were redone."""
    _triaged(led, _obj([_settled()]))
    _commit(led.repo, "a.py", "two\n")
    led.start()
    assert "not added yet" in led.fail("set", "--id", "F-001", "--to", "rejected", "--by", "user")["error"]


@pytest.mark.parametrize("answer", ["another option", "skip", "follow-up"])
def test_a_change_on_a_closed_factory_loop_ends_with_the_same_finish(
    led: Ledger, issues: FakeIssues, answer: str
) -> None:
    """AC-6 — ``set``, the new commit, ``close-round``, ``next-round`` (``done``), ``finish``; no second PR comment."""
    pushed = _pushes(led)
    _closed_factory_loop(led)
    if answer == "another option":
        led.set("F-001", "accepted", note="(b) reword the contract")
    elif answer == "skip":
        led.set("F-001", "rejected", "user")
    else:
        led.ok("set", "--id", "F-001", "--to", "rejected", "--by", "user", "--followup")
    _commit(led.repo, "a.py", "the other way\n")
    assert led.ok("close-round")["committed"] is True
    assert led.next()["action"] == "done"
    if answer == "follow-up":
        assert led.fail("finish")["keys"] == ["F-001"]
        _file(led, "F-001")
    out = led.ok("finish")
    assert (out["comment"], out["settled"]) == ("already there", [])
    assert pushed[-1] == _head(led.repo)
    assert len(led.gh.comments) == 1


@pytest.mark.parametrize(("to", "by"), [("accepted", None), ("rejected", "user")])
def test_a_change_in_a_product_loop_is_reviewed(led: Ledger, to: str, by: str | None) -> None:
    """The existing rules apply: the code committed after the change is reviewed."""
    _triaged(led, _obj([_settled()]))
    _commit(led.repo, "a.py", "two\n")
    _triaged(led, _obj([], [_check("F-001")]))
    assert led.next()["action"] == "done"
    led.set("F-001", to, by)
    _commit(led.repo, "a.py", "three\n")
    led.ok("close-round")
    assert led.next()["action"] == "review"

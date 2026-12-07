"""Tests for ``scripts/qs/review_ledger.py`` (QS-453 D2, QS-455 D1).

The ledger is the review loop's durable record of findings, decisions
and state history, and the place every loop rule lives (QS-455 DEC-4).
These tests are its coverage contract: the gate does not measure
``scripts/`` coverage, so every transition-table row, every forbidden
class, every validation and reconciliation rule, every ``start-round``
branch, every ``next-round`` rule, every triage bucket and six
end-to-end scenarios each have a named test here.

Every test drives ``main()`` in-process against an isolated real git
repo under ``tmp_path`` (``_repo`` fixture — the env-isolation pattern of
``tests/qs/_gitrepo.py``).
"""

from __future__ import annotations

import importlib
import io
import json
import runpy
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "qs" / "review_ledger.py"
ISSUE = 7
LEDGER_REL = f"docs/stories/QS-{ISSUE}.review_ledger.json"
LANE = "feature-factory"
NOW = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)
LEGACY_LEDGER = REPO_ROOT / "docs" / "stories" / "QS-453.review_ledger.json"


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
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "QS Test")
    _git(repo, "config", "user.email", "qs@example.invalid")
    _commit(repo, "a.py", "one\n")
    return repo.resolve()


@pytest.fixture
def mod() -> ModuleType:
    return importlib.import_module("review_ledger")


def _finding(
    key: str = "C-1",
    *,
    source: str = "qs-review-edge-case-hunter",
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


def _keys_of(stdin: Any) -> list[str]:
    """The consolidated keys an ``add`` object carries — what the orchestrator passes as ``--keys``."""
    findings = stdin.get("findings") if isinstance(stdin, dict) else None
    if not isinstance(findings, list):
        return []
    keys = [f["key"] for f in findings if isinstance(f, dict) and isinstance(f.get("key"), str)]
    return list(dict.fromkeys(keys))  # deduped, so _validate's own duplicate-key branch is reached (fix #03 F-033)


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
        self.auto_coderabbit = True  # False: pass ``add`` exactly the flags the test gives

    def __call__(self, cmd: str, *args: str, stdin: Any = None) -> tuple[int, Any]:
        if stdin is not None:
            text = stdin if isinstance(stdin, str) else json.dumps(stdin)
            self.monkeypatch.setattr(sys, "stdin", io.StringIO(text))
        if cmd == "add" and not any(a.startswith("--keys") for a in args):
            args = (*args, f"--keys={','.join(_keys_of(stdin))}")
        auto = self.auto_coderabbit and not any(a.startswith("--coderabbit") for a in args)
        if cmd == "add" and auto and self._expects_coderabbit():
            args = (*args, "--coderabbit=ok")  # what the loop passes when the wrapper answered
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

    def _expects_coderabbit(self) -> bool:
        try:
            return self.data()["rounds"][-1].get("coderabbit_expected") is not None
        except OSError, ValueError, LookupError, AttributeError, TypeError:
            return False

    # -- round plumbing ------------------------------------------------------

    def start(self, *extra: str) -> dict[str, Any]:
        lane = () if any(a.startswith("--lane") for a in extra) else ("--lane", LANE)
        return self.ok("start-round", "--head", _head(self.repo), *lane, *extra)

    def next(self) -> dict[str, Any]:
        return self.ok("next-round")

    def add(self, obj: dict[str, Any]) -> dict[str, Any]:
        return self.ok("add", stdin=obj)

    def set(self, fid: str, to: str, by: str | None = None, note: str | None = None) -> dict[str, Any]:
        args = ["--id", fid, "--to", to]
        if by is not None:
            args += ["--by", by]
        if note is not None:
            args += ["--note", note]
        return self.ok("set", *args)

    def commit_ledger(self) -> None:
        _git(self.repo, "add", "--", LEDGER_REL)
        _git(self.repo, "commit", "-q", "-m", "ledger", "--", LEDGER_REL)

    def round(
        self, obj: dict[str, Any], decisions: dict[str, tuple[str, str | None]] | None = None, *extra: str
    ) -> dict[str, Any]:
        """start-round → add → set each decision → check-round → commit the ledger."""
        self.start(*extra)
        result = self.add(obj)
        for fid, (to, by) in (decisions or {}).items():
            self.set(fid, to, by)
        self.ok("check-round")
        self.commit_ledger()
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
    "evidence_without_verdict": _obj([_bad(verdict=None, source="orchestrator:doc-maintenance")]),
    "verdict_without_evidence": _obj([_bad(evidence=None)]),
    "note_not_string": _obj([_bad(note=3)]),
    "promote_unverified": _obj([_bad(severity="nice-to-have", graded="should-fix", verdict=None, evidence=None)]),
    "demoted_blocking_without_verdict": _obj([_bad(graded="nice-to-have", verdict=None, evidence=None)]),
    "verified_blocking_without_verdict": _obj([_bad(verdict=None, evidence=None)]),
    "verified_without_scenario_not_demoted": _obj([_bad(reproduces_when=None)]),
    "must_fix_plausible": _obj([_bad(verdict="PLAUSIBLE")]),
    "must_fix_refuted": _obj([_bad(verdict="REFUTED")]),
    "promote_to_must_fix_plausible": _obj([_bad(severity="should-fix", graded="must-fix", verdict="PLAUSIBLE")]),
    "doc_maintenance_regraded": _obj(
        [
            _bad(
                source="orchestrator:doc-maintenance",
                severity="should-fix",
                graded="must-fix",
                verdict=None,
                evidence=None,
            )
        ]
    ),
    "needs_user_not_bool": _obj([{**_finding(), "needs_user": "yes"}]),
    "needs_user_refuted": _obj([_bad(verdict="REFUTED", reproduces_when=None, graded="nice-to-have", needs_user=True)]),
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
        _finding(verdict=None, evidence=None, source="orchestrator:doc-maintenance"),
        _finding(reproduces_when=None, source="qs-review-acceptance-auditor"),
        _finding(reproduces_when=None, source="qs-review-regression-proof"),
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
        "doc-maintenance",
        "acceptance-exempt",
        "regression-exempt",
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
        ("doc_maintenance_regraded", "graded"),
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


def test_add_rejects_dropped(led: Ledger) -> None:
    """DEC-21: a consolidation that left a reviewer finding without a key is refused."""
    led.start()
    err = led.fail("add", stdin=_VALIDATION_CASES["dropped_non_empty"])
    assert err == {"error": "consolidation dropped findings", "dropped": ["edge-case-hunter: the second finding"]}
    assert led.data()["rounds"][-1]["added"] is False
    led.add({**_obj([_finding()]), "dropped": []})  # an empty list is the normal case


def test_add_coderabbit_flag_required_when_expected(led: Ledger) -> None:
    led.start()  # round 1 polls CodeRabbit
    led.auto_coderabbit = False
    err = led.fail("add", "--keys=", stdin=_obj())
    assert "--coderabbit is required" in err["error"]
    assert led.data()["rounds"][-1]["added"] is False
    led.ok("add", "--coderabbit", "unavailable", stdin=_obj())
    assert led.data()["rounds"][-1]["coderabbit"] == "unavailable"


def test_add_coderabbit_flag_refused_when_not_expected(led: Ledger) -> None:
    led.round(_obj())
    _commit(led.repo, "a.py", "two\n")
    assert led.start()["coderabbit"] is None  # round 1 got a result: no retry
    err = led.fail("add", "--coderabbit", "ok", stdin=_obj())
    assert "--coderabbit is not allowed" in err["error"]
    led.add(_obj())
    assert led.data()["rounds"][-1]["coderabbit"] is None


@pytest.mark.parametrize("args", [("--coderabbit", "ok", "--coderabbit-wait", "5"), ("--coderabbit-wait", "5")])
def test_add_coderabbit_flag_wait_needs_unavailable(led: Ledger, args: tuple[str, ...]) -> None:
    led.start()
    led.fail("add", *args, stdin=_obj())
    assert led.data()["rounds"][-1]["added"] is False


def test_add_coderabbit_flag_wait_rejects_negative_and_non_integer(led: Ledger) -> None:
    led.start()
    led.fail("add", "--coderabbit", "unavailable", "--coderabbit-wait=-1", stdin=_obj())
    assert led.fail("add", "--coderabbit", "unavailable", "--coderabbit-wait", "soon", stdin=_obj())[
        "error"
    ].startswith("usage:")


def test_add_coderabbit_flag_wait_out_of_range_is_a_json_error(led: Ledger) -> None:
    """Review fix F-012: a garbled delay never surfaces as a traceback."""
    led.start()
    err = led.fail("add", "--coderabbit", "unavailable", "--coderabbit-wait", "99999999999", stdin=_obj())
    assert "--coderabbit-wait" in err["error"]
    assert led.data()["rounds"][-1]["added"] is False


def test_add_coderabbit_flag_wait_stores_retry_time(led: Ledger, mod: ModuleType) -> None:
    led.monkeypatch.setattr(mod, "_now", lambda: NOW)
    led.start()
    led.ok("add", "--coderabbit", "unavailable", "--coderabbit-wait", "46", stdin=_obj())
    rnd = led.data()["rounds"][-1]
    assert rnd["coderabbit_retry_at"] == (NOW + timedelta(minutes=46)).isoformat(timespec="seconds")
    assert datetime.fromisoformat(rnd["coderabbit_retry_at"]).utcoffset() == timedelta(0)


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
    assert (rnd1["verify_mode"], rnd1["coderabbit"], rnd1["coderabbit_retry_at"]) == ("verified", "ok", None)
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
        "reason": None,
        "roster": [
            "qs-review-blind-hunter",
            "qs-review-edge-case-hunter",
            "qs-review-acceptance-auditor",
            "qs-review-coderabbit",
        ],
        "coderabbit": "poll",
        "coderabbit_read": False,
    }
    assert led.data()["rounds"] == [
        {"n": 1, "head": _head(led.repo), "added": False, "mode": "full", "coderabbit_expected": "poll", "flags": []}
    ]


def test_start_round_unknown_head_fails(led: Ledger) -> None:
    assert led.fail("start-round", "--head", "nope-not-a-sha", "--lane", LANE)["head"] == "nope-not-a-sha"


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
    out = led.fail("start-round", "--head", _head(led.repo), "--lane", LANE)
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
        "reason": None,
        "roster": [],
        "coderabbit": None,
        "coderabbit_read": True,
    }
    assert len(led.data()["rounds"]) == 1


def test_start_round_no_change_after_ledger_only_commit(led: Ledger) -> None:
    led.round(_obj())  # the ledger commit itself moved HEAD
    assert led.start()["status"] == "no-change"


def test_start_round_story_only_commit_is_new(led: Ledger) -> None:
    led.round(_obj())
    _commit(led.repo, f"docs/stories/QS-{ISSUE}.story.md", "story\n")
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
    _git(led.repo, "checkout", "-q", "main")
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
    _git(led.repo, "checkout", "-q", "main")
    _commit(led.repo, "a.py", "three\n")
    _git(led.repo, "merge", "-q", "--no-ff", "-m", "merge side", "side")
    out = led.start()
    assert (out["mode"], out["reason"]) == ("full", "merge commit since base")


# ---------------------------------------------------------------------------
# check-round
# ---------------------------------------------------------------------------


def test_check_round_open_fails(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding(), _finding("C-2")]))
    led.set("F-001", "accepted")
    out = led.fail("check-round")
    assert out["open"] == ["F-002"]


def test_check_round_clean_and_empty(led: Ledger) -> None:
    assert led.ok("check-round") == {"accepted_unchecked": []}
    led.start()
    led.add(_obj([_finding()]))
    led.set("F-001", "accepted")
    assert led.ok("check-round") == {"accepted_unchecked": []}  # decided this round → not "unchecked"


def test_check_round_reports_accepted_unchecked(led: Ledger) -> None:
    _accepted_round1(led)
    led.start()
    led.add(_obj([], mode="fallback"))
    assert led.ok("check-round") == {"accepted_unchecked": ["F-001"]}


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
        "| F-001 | 1 | qs-review-edge-case-hunter | must-fix | a.py:1 | pipe \\| inside | rejected | user |  |"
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
    led.fail("check-round", code=2)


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
    assert mod.main(["start-round", "--issue", str(ISSUE), "--head", "HEAD", "--lane", LANE]) == 0
    assert (_repo / LEDGER_REL).exists()
    capsys.readouterr()
    assert mod.main(["show", "--issue", str(ISSUE), "--root", str(sub)]) == 0
    assert json.loads(capsys.readouterr().out)["rounds"][0]["n"] == 1


def test_script_main_entry(_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert SCRIPT_PATH.is_file()
    monkeypatch.setattr("sys.argv", [str(SCRIPT_PATH), "check-round", "--issue", str(ISSUE), "--root", str(_repo)])
    with pytest.raises(SystemExit) as excinfo:
        runpy.run_path(str(SCRIPT_PATH), run_name="__main__")
    assert excinfo.value.code == 0


# ---------------------------------------------------------------------------
# End-to-end scenarios (AC-3)
# ---------------------------------------------------------------------------


def test_scenario_1_accept_then_resolved_plus_coderabbit_repeat(led: Ledger) -> None:
    _accepted_round1(led)
    out = led.round(
        _obj([_finding(source="qs-review-coderabbit", kind="DUPLICATE", ref="F-001")], [_check("F-001", "RESOLVED")])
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
    led.ok("check-round")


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
    err = led.fail("start-round", "--head", _head(led.repo), "--lane", LANE)
    assert err["error"] == "round 1 is recorded but not committed"
    assert led.ok("triage")["applied"] == [{"id": "F-001", "bucket": "Blocking", "to": "accepted", "by": "auto"}]
    led.ok("check-round")
    led.commit_ledger()
    assert [f["id"] for f in led.data()["findings"]] == ["F-001"]
    assert led.next()["action"] == "review"  # the push is this round's fix as far as the ledger can tell
    assert led.start()["round"] == 2


def test_scenario_5_fallback_round_then_verified_checks_it(led: Ledger) -> None:
    _accepted_round1(led)
    led.start()
    led.add(_obj([_unverified()], mode="fallback"))
    led.set("F-002", "accepted")
    assert led.ok("check-round") == {"accepted_unchecked": ["F-001"]}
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
    assert led.ok("check-round") == {"accepted_unchecked": []}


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
    err = led.fail("start-round", "--head", _head(led.repo), "--lane", LANE)
    assert err["open"] == ["F-002"]
    assert "next-round" in err["hint"]
    led.fail("add", stdin=_obj())  # still no second add
    led.set("F-002", "rejected", "user")
    assert led.ok("check-round") == {"accepted_unchecked": []}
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
        err = led.fail("start-round", "--head", _head(led.repo), "--lane", LANE)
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


@pytest.mark.parametrize(("keys", "missing", "extra"), [("C-1,C-2", ["C-2"], []), ("", [], ["C-1"])])
def test_fix02_f015_add_rejects_a_findings_key_set_mismatch(
    led: Ledger, keys: str, missing: list[str], extra: list[str]
) -> None:
    led.start()
    err = led.fail("add", f"--keys={keys}", stdin=_obj([_finding("C-1")]))
    assert (err["missing"], err["extra"]) == (missing, extra)
    assert led.data()["rounds"][-1]["added"] is False


def test_fix02_f015_add_requires_keys_and_rejects_duplicates(led: Ledger, mod: ModuleType) -> None:
    led.start()
    assert mod.main(["add", "--issue", str(ISSUE), "--root", str(led.repo)]) == 1
    led.fail("add", "--keys=C-1,C-1", stdin=_obj([_finding("C-1")]))


def test_fix02_f015_add_accepts_matching_keys_in_any_order(led: Ledger) -> None:
    led.start()
    out = led.ok("add", "--keys= C-2 , C-1 ", stdin=_obj([_finding("C-1"), _finding("C-2")]))
    assert set(out["findings"]) == {"C-1", "C-2"}


def test_fix02_f029_start_round_keeps_uncommitted_recovery_decisions(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding(), _finding("C-2")]))
    led.commit_ledger()  # committed unfinished: F-001 and F-002 open
    led.set("F-001", "accepted")  # recovery decision, not committed yet
    err = led.fail("start-round", "--head", _head(led.repo), "--lane", LANE)
    assert err["open"] == ["F-002"]
    assert err["discarded"] is False
    assert led.finding("F-001")["state"] == "accepted"  # kept


def test_fix02_f030_check_round_fails_before_add(led: Ledger) -> None:
    led.start()
    err = led.fail("check-round")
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
    out = led.ok("add", "--keys", "", stdin=_obj([], [_check("F-001")]))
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
    err = led.fail("start-round", "--head", _head(led.repo), "--lane", LANE)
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
    assert led.fail("start-round", "--head", _head(led.repo), "--lane", LANE)["round"] == 1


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
    err = led.fail("start-round", "--head", _head(led.repo), "--lane", LANE)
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
# QS-455 — start-round: lane, roster, CodeRabbit (C-4, AC-6)
# ---------------------------------------------------------------------------

_BLIND, _EDGE, _ACCEPT = "qs-review-blind-hunter", "qs-review-edge-case-hunter", "qs-review-acceptance-auditor"
_REGRESSION, _RABBIT = "qs-review-regression-proof", "qs-review-coderabbit"
_ALL_LANES = ("bug-product", "bug-factory", "feature-product", "feature-factory")


@pytest.mark.parametrize("lane", _ALL_LANES)
def test_start_round_roster(led: Ledger, mod: ModuleType, lane: str) -> None:
    """Every lane x mode of C-4; CodeRabbit joins the roster only when it is expected."""
    assert mod.LANES == _ALL_LANES
    bug = lane == "bug-product"
    full = [_EDGE, _REGRESSION] if bug else [_BLIND, _EDGE, _ACCEPT]
    delta = [_EDGE] if bug else [_EDGE, _BLIND]
    out1 = led.start("--lane", lane)
    assert (out1["mode"], out1["roster"]) == ("full", [*full, _RABBIT])
    led.add(_obj())
    led.commit_ledger()
    _commit(led.repo, "a.py", "two\n")
    out2 = led.start("--lane", lane)
    assert (out2["mode"], out2["roster"]) == ("full", full)
    led.add(_obj())
    led.commit_ledger()
    _commit(led.repo, "a.py", "three\n")
    out3 = led.start("--lane", lane)
    assert (out3["mode"], out3["roster"]) == ("delta", delta)
    led.add(_obj())
    led.commit_ledger()
    out4 = led.start("--lane", lane, "--coderabbit")
    assert (out4["mode"], out4["roster"]) == ("coderabbit", [_RABBIT])
    assert mod._roster(lane, "check") == []  # QS-479 C1: a check round has no reviewer, in any lane


@pytest.mark.parametrize("lane", ["epic-factory", "epic-product"])
def test_start_round_refuses_a_removed_lane(led: Ledger, lane: str) -> None:
    """QS-473 (AC-8, C9): a removed lane is refused like any unknown lane,
    and the refusal says "one of the four lanes"."""
    out = led.fail("start-round", "--head", _head(led.repo), "--lane", lane)
    assert "one of the four lanes" in out["error"]
    assert out["lanes"] == ["bug-product", "bug-factory", "feature-product", "feature-factory"]


def _round1(led: Ledger, coderabbit: str) -> None:
    led.start()
    led.ok("add", "--coderabbit", coderabbit, stdin=_obj())
    led.commit_ledger()


@pytest.mark.parametrize(
    ("case", "expected", "mode"),
    [
        ("round-1", "poll", "full"),
        ("round-1-flag", "poll", "full"),  # review fix F-010: nothing to ask again before the first read
        ("round-2-after-ok", None, "full"),
        ("round-2-after-unavailable", "trigger", "full"),
        ("round-2-flag", "trigger", "full"),
        ("round-3-after-unavailable", None, "delta"),
        ("round-3-flag", "trigger", "delta"),
        ("forced-full-round-3-after-unavailable", None, "full"),
        ("unchanged-flag", "trigger", "coderabbit"),
        ("unchanged-flag-forced", "trigger", "full"),
    ],
)
def test_start_round_coderabbit(led: Ledger, case: str, expected: str | None, mode: str) -> None:
    """C-4 / DEC-13: poll in round 1, one retry in a full round 2, then only on request."""
    extra: tuple[str, ...] = ("--coderabbit",) if "flag" in case else ()
    if "forced" in case:
        extra = (*extra, "--force-full")
    if not case.startswith("round-1"):
        _round1(led, "ok" if case == "round-2-after-ok" else "unavailable")
        if not case.startswith("unchanged"):
            _commit(led.repo, "a.py", "two\n")
    if "round-3" in case:
        led.round(_obj())  # round 2 retried CodeRabbit; the helper records its answer
        _commit(led.repo, "a.py", "three\n")
    out = led.start(*extra)
    assert (out["status"], out["coderabbit"], out["mode"]) == ("new", expected, mode)
    assert (_RABBIT in out["roster"]) is (expected is not None)
    rnd = led.data()["rounds"][-1]
    assert (rnd["coderabbit_expected"], rnd["mode"]) == (expected, mode)


def test_start_round_coderabbit_only_round_on_unchanged_head(led: Ledger) -> None:
    """``--coderabbit`` replaces the ``no-change`` answer by a CodeRabbit-only round."""
    _round1(led, "unavailable")
    assert led.start()["status"] == "no-change"
    out = led.start("--coderabbit")
    assert out == {
        "status": "new",
        "discarded": False,
        "round": 2,
        "mode": "coderabbit",
        "base": None,
        "reason": "coderabbit only",
        "roster": [_RABBIT],
        "coderabbit": "trigger",
        "coderabbit_read": False,
    }
    led.auto_coderabbit = False
    led.fail("add", "--keys=", stdin=_obj())  # the result is required
    led.ok("add", "--coderabbit", "ok", stdin=_obj([_finding(source=_RABBIT)]))
    assert led.data()["rounds"][-1]["coderabbit"] == "ok"


def test_start_round_coderabbit_waits_for_the_stated_retry_time(led: Ledger, mod: ModuleType) -> None:
    """Review fix F-002: the one retry is not spent before CodeRabbit's stated retry time.

    Round 1 is unavailable for 30 minutes and has a fix. Round 2 starts 10 minutes later: no
    CodeRabbit. Round 3 starts after the retry time: the retry happens there, in a delta round.
    """
    led.monkeypatch.setattr(mod, "_now", lambda: NOW)
    led.start()
    led.ok("add", "--coderabbit", "unavailable", "--coderabbit-wait", "30", stdin=_obj([_finding()]))
    led.set("F-001", "accepted")
    led.commit_ledger()
    _commit(led.repo, "a.py", "fix 1\n")

    led.monkeypatch.setattr(mod, "_now", lambda: NOW + timedelta(minutes=10))
    out2 = led.start()
    assert (out2["round"], out2["coderabbit"], out2["coderabbit_read"]) == (2, None, False)
    assert _RABBIT not in out2["roster"]
    led.add(_obj([_finding()], [_check("F-001")]))
    led.set("F-002", "accepted")
    led.commit_ledger()
    _commit(led.repo, "a.py", "fix 2\n")

    led.monkeypatch.setattr(mod, "_now", lambda: NOW + timedelta(minutes=30))
    out3 = led.start()
    assert (out3["round"], out3["mode"], out3["coderabbit"]) == (3, "delta", "trigger")
    assert out3["roster"] == [_EDGE, _BLIND, _RABBIT]
    led.ok("add", "--coderabbit", "ok", stdin=_obj([], [_check("F-002")]))
    led.commit_ledger()
    _commit(led.repo, "a.py", "later\n")
    out4 = led.start()  # the retry is spent, and a review was read
    assert (out4["coderabbit"], out4["coderabbit_read"]) == (None, True)


@pytest.mark.parametrize(("first", "expected"), [("ok", True), ("unavailable", False)])
def test_start_round_reports_whether_a_coderabbit_review_was_read(led: Ledger, first: str, expected: bool) -> None:
    """Review fix F-005: the wrapper is told whether a CodeRabbit review was already read."""
    assert led.start()["coderabbit_read"] is False
    led.ok("add", "--coderabbit", first, stdin=_obj())
    led.commit_ledger()
    assert led.start("--coderabbit")["coderabbit_read"] is expected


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
    err = led.fail("start-round", "--head", _head(led.repo), "--lane", LANE)
    assert err["error"] == "round 1 was committed before its findings were recorded"
    assert err["round"] == 1 and "hint" in err
    assert led.path.read_bytes() == before
    assert len(led.data()["rounds"]) == 1


@pytest.mark.parametrize("lane", [None, "feature", "review-task"])
def test_start_round_requires_lane(led: Ledger, lane: str | None) -> None:
    args = () if lane is None else ("--lane", lane)
    err = led.fail("start-round", "--head", _head(led.repo), *args)
    assert "--lane is required" in err["error"]
    assert err["discarded"] is False
    assert not led.path.exists()


def test_start_round_lane_error_says_a_round_was_discarded(led: Ledger) -> None:
    """Review fix F-020: the dirty unfinished round is reset before the lane check — say so."""
    led.start()
    err = led.fail("start-round", "--head", _head(led.repo))
    assert "--lane is required" in err["error"]
    assert err["discarded"] is True


def test_start_round_requires_lane_after_the_existing_checks(led: Ledger) -> None:
    """C-4: a missing lane never masks the head and lifecycle errors."""
    assert led.fail("start-round", "--head", "nope-not-a-sha")["error"] == "unknown commit"
    led.start()
    led.add(_obj([_finding()]))
    led.commit_ledger()  # committed unfinished
    assert led.fail("start-round", "--head", _head(led.repo))["error"] == "round 1 committed unfinished"


def test_start_round_committed_unfinished_no_longer_lists_fix_plans(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding()]))
    led.commit_ledger()
    err = led.fail("start-round", "--head", _head(led.repo), "--lane", LANE)
    assert set(err) == {"error", "round", "open", "changed_since_round", "hint", "discarded"}


# ---------------------------------------------------------------------------
# QS-455 — set --by auto (C-10, AC-5)
# ---------------------------------------------------------------------------


def test_set_by_auto_records_the_label(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding()]))
    assert led.set("F-001", "accepted", "auto") == {"id": "F-001", "state": "accepted", "superseded": None}
    f = led.finding("F-001")
    assert (f["state"], f["rejected_by"], f["decided_round"]) == ("accepted", None, 1)
    assert f["history"][-1] == {"round": 1, "from": "open", "to": "accepted", "note": "auto: fix"}


def test_set_by_auto_with_rejected_fails(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding()]))
    assert "--by auto" in led.fail("set", "--id", "F-001", "--to", "rejected", "--by", "auto")["error"]
    assert led.finding("F-001")["state"] == "open"


def test_set_by_auto_keeps_the_chosen_option_in_the_note(led: Ledger) -> None:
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
    # only for a must-fix, or for a should-fix in rounds 1 and 2; a nice-to-have that carries a
    # question is still asked in rounds 1 and 2, with "skip" first (D15).
    "needs-user-nice-to-have": (_t_needs_user_in(1, "nice-to-have"), "F-001", "Discuss", ("user", "skip")),
    "round-2-needs-user-nice-to-have": (_t_needs_user_in(2, "nice-to-have"), "F-001", "Discuss", ("user", "skip")),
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
            }
        ]
        assert f["state"] == "open"
        return
    to, by, note = decision
    assert out == {"round": out["round"], "applied": [{"id": fid, "bucket": bucket, "to": to, "by": by}], "user": []}
    assert (f["state"], f["decided_round"]) == (to, out["round"])
    assert f["rejected_by"] == (by if to == "rejected" else None)
    assert f["history"][-1]["note"] == note
    led.ok("check-round")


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
    assert led.fail("check-round")["open"] == ["F-002"]
    led.set("F-002", "rejected", "user")  # the user's "skip"
    led.ok("check-round")


def test_triage_idempotent(led: Ledger) -> None:
    led.start()
    led.add(_obj([_finding("C-1"), _finding("C-2", needs_user=True)]))
    first = led.ok("triage")
    saved = led.path.read_text(encoding="utf-8")
    again = led.ok("triage")
    assert led.path.read_text(encoding="utf-8") == saved
    assert again == {"round": 1, "applied": [], "user": first["user"]}
    led.set("F-002", "accepted")
    led.commit_ledger()
    committed = led.path.read_text(encoding="utf-8")
    assert led.ok("triage") == {"round": 1, "applied": [], "user": []}  # a finished round: nothing to do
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
    led.ok("check-round")


def test_triage_accepted_flip_flop_default_cannot_happen_but_supersede_is_shared(led: Ledger) -> None:
    """The user's "fix" on a FLIP-FLOP goes through ``set``: same supersede code as before."""
    _t_flip_flop(led)
    assert [u["id"] for u in led.ok("triage")["user"]] == ["F-002"]
    assert led.set("F-002", "accepted")["superseded"] == "F-001"


def test_bucket_reads_defaults_from_a_legacy_round(mod: ModuleType) -> None:
    """A round written before QS-455 has no ``effects`` / ``verify_mode``; a finding has no ``needs_user``."""
    finding = {"id": "F-001", "severity": "must-fix", "verdict": "CONFIRMED"}
    assert mod._bucket(finding, {"n": 9, "head": "x", "added": True}) == "Blocking"
    assert mod._bucket({**finding, "severity": "should-fix"}, {"n": 9}) == "Late should-fix"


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


def _n_coderabbit(wait: int | None) -> Callable[[Ledger], None]:
    def build(led: Ledger) -> None:
        led.start()
        args = ("--coderabbit-wait", str(wait)) if wait is not None else ()
        led.ok("add", "--coderabbit", "unavailable", *args, stdin=_obj())
        led.commit_ledger()

    return build


def _n_coderabbit_round_2(led: Ledger) -> None:
    _round1(led, "unavailable")
    led.start("--coderabbit")
    led.ok("add", "--coderabbit", "unavailable", "--coderabbit-wait", "5", stdin=_obj())
    led.commit_ledger()


def _n_coderabbit_unavailable_with_a_fix(led: Ledger) -> None:
    led.start()
    led.ok("add", "--coderabbit", "unavailable", "--coderabbit-wait", "5", stdin=_obj([_finding()]))
    led.set("F-001", "accepted")
    led.commit_ledger()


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


def _n_code_after_coderabbit_unavailable(led: Ledger) -> None:
    _n_coderabbit(5)(led)
    _commit(led.repo, "a.py", "landed after the review\n")


def _n_unknown_head_after_clean_round(led: Ledger) -> None:
    led.round(_obj())
    data = led.data()
    data["rounds"][-1]["head"] = "0" * 40  # not a commit of this repo: nothing provable
    led.write(data)
    led.commit_ledger()


def _n_coderabbit_owed_after_round_2(wait: int) -> Callable[[Ledger], None]:
    """Round 1: CodeRabbit unavailable for ``wait`` minutes, and one fix. Round 2 starts at
    once (before the retry time, so without CodeRabbit) and resolves it."""

    def build(led: Ledger) -> None:
        led.start()
        led.ok("add", "--coderabbit", "unavailable", "--coderabbit-wait", str(wait), stdin=_obj([_finding()]))
        led.set("F-001", "accepted")
        led.commit_ledger()
        _commit(led.repo, "a.py", "fix\n")
        assert led.start()["coderabbit"] is None
        led.add(_obj([], [_check("F-001")]))
        led.commit_ledger()

    return build


def _n_at_cap_without_must_fix(led: Ledger) -> None:
    """Round 4 accepts a ``should-fix`` — by ``set``, as a ledger written under the old rules holds one."""
    _accepting_rounds(led, 3)
    _commit(led.repo, "a.py", "fix 3\n")
    led.round(_obj([_finding(severity="should-fix")], [_check("F-003")]), {"F-004": ("accepted", None)})


def _tally(*must_fix: int) -> list[dict[str, int]]:
    """The ``tally`` of rounds that each reported ``must_fix[i]`` findings, all of them ``must-fix``."""
    return [{"round": i, "findings": k, "must_fix": k} for i, k in enumerate(must_fix, start=1)]


# case → (builder, action, reason or None, fields)
_NEXT_CASES: dict[str, tuple[Callable[[Ledger], None], str, str | None, dict[str, Any]]] = {
    "r1-no-ledger": (_n_no_ledger, "review", None, {"round": 0, "max": 4, "recommended": None, "tally": []}),
    "r2-closed-uncommitted": (_n_closed_uncommitted, "done", None, {"round": 4, "fix": ["F-004"]}),
    "r2-closed-committed": (_n_closed_committed, "done", None, {"round": 4}),
    "r3-started-not-added": (_n_started_not_added, "review", None, {"round": 1}),
    "r3-review-again-after-close": (_n_reviewed_again_after_close, "review", None, {"round": 5}),
    "r4-open": (_n_open, "triage", None, {"open": ["F-001"], "fix": []}),
    "r4-decided-uncommitted": (_n_decided_uncommitted, "triage", None, {"open": [], "fix": ["F-001"]}),
    "r4-extend-uncommitted": (_n_extended_uncommitted, "triage", None, {"max": 5}),
    # Review fix F-014: a clean loop does not hand unreviewed code to finish-task.
    "r4b-code-after-clean-round": (_n_code_after_clean_round, "review", None, {"round": 1, "coderabbit_wait": None}),
    "r4b-code-after-resolved-round-2": (_n_code_after_resolved_round_2, "review", None, {"round": 2}),
    "r4b-code-outranks-coderabbit": (_n_code_after_coderabbit_unavailable, "review", None, {"coderabbit_wait": None}),
    "r6-unknown-head-is-not-a-change": (_n_unknown_head_after_clean_round, "done", None, {"round": 1}),
    # Review fix F-002: the retry is still owed after a round that started before the retry time.
    "r5-owed-after-round-2-in-5-min": (
        _n_coderabbit_owed_after_round_2(5),
        "review",
        None,
        {"round": 2, "coderabbit_wait": 300},
    ),
    "r5-owed-after-round-2-in-46-min": (
        _n_coderabbit_owed_after_round_2(46),
        "ask-user",
        "coderabbit",
        {"round": 2, "coderabbit_wait": 2760},
    ),
    "r5-retry-in-5-min": (_n_coderabbit(5), "review", None, {"coderabbit_wait": 300, "round": 1}),
    "r5-retry-in-10-min": (_n_coderabbit(10), "review", None, {"coderabbit_wait": 600}),
    "r5-retry-time-passed": (_n_coderabbit(0), "review", None, {"coderabbit_wait": 0}),
    "r5-retry-in-46-min": (_n_coderabbit(46), "ask-user", "coderabbit", {"coderabbit_wait": 2760}),
    "r5-retry-unknown": (_n_coderabbit(None), "ask-user", "coderabbit", {"coderabbit_wait": None}),
    "r6-coderabbit-unavailable-in-round-2": (
        _n_coderabbit_round_2,
        "done",
        None,
        {"round": 2, "coderabbit_wait": None},
    ),
    "r6-clean-round-1": (_n_clean_round_1, "done", None, {"round": 1, "coderabbit_wait": None}),
    "r6-resolved-in-round-2": (
        _n_resolved_round_2,
        "done",
        None,
        {"round": 2, "fix": [], "unchecked": [], "recommended": None, "tally": _tally(1, 0)},
    ),
    "r7-fallback-unchecked": (_n_unchecked, "ask-user", "unverified", {"fix": [], "unchecked": ["F-001"]}),
    "r8-at-cap": (
        _n_rounds(4),
        "ask-user",
        "cap",
        {"round": 4, "max": 4, "fix": ["F-004"], "recommended": "extend", "tally": _tally(1, 1, 1, 1)},
    ),
    "r8-at-cap-fix-committed": (
        _n_at_cap_fix_committed,
        "ask-user",
        "cap",
        {"round": 4, "recommended": "extend", "tally": _tally(1, 1, 1, 1)},
    ),
    "r8-extended-round-5": (
        _n_extended_round_5,
        "ask-user",
        "cap",
        {"round": 5, "max": 5, "recommended": "extend", "tally": _tally(1, 1, 1, 1, 1)},
    ),
    # QS-479 C3: nothing accepted in the last round is a must-fix — the answer is "finish".
    "r8-at-cap-without-must-fix": (
        _n_at_cap_without_must_fix,
        "ask-user",
        "cap",
        {
            "round": 4,
            "max": 4,
            "fix": ["F-004"],
            "recommended": "finish",
            "tally": [*_tally(1, 1, 1), {"round": 4, "findings": 1, "must_fix": 0}],
        },
    ),
    "r9-fix-committed": (_n_fix_committed, "review", None, {"fix": ["F-001"], "coderabbit_wait": None}),
    "r10-fix-pending": (_n_fix_pending, "fix-then-review", None, {"round": 1, "fix": ["F-001"], "unchecked": []}),
    "r10-below-cap": (_n_rounds(3), "fix-then-review", None, {"round": 3, "max": 4, "fix": ["F-003"]}),
    "r10-extended": (_n_extended, "fix-then-review", None, {"round": 4, "max": 5, "fix": ["F-004"]}),
    "r10-fallback-unchecked-and-fix": (
        _n_unchecked_and_fix,
        "fix-then-review",
        None,
        {"fix": ["F-002"], "unchecked": ["F-001"]},
    ),
    "r10-coderabbit-unavailable-with-a-fix": (
        _n_coderabbit_unavailable_with_a_fix,
        "fix-then-review",
        None,
        {"coderabbit_wait": None},
    ),
}


@pytest.mark.parametrize("case", sorted(_NEXT_CASES))
def test_next_round_rule_table(led: Ledger, mod: ModuleType, case: str) -> None:
    """C-1, first match: every row, and the boundaries AC-1 names."""
    led.monkeypatch.setattr(mod, "_now", lambda: NOW)
    build, action, reason, fields = _NEXT_CASES[case]
    build(led)
    out = led.next()
    assert set(out) == {
        "action",
        "round",
        "max",
        "fix",
        "unchecked",
        "open",
        "reason",
        "coderabbit_wait",
        "recommended",
        "tally",
    }
    assert out["action"] == action, out
    # QS-479 C3: ``recommended`` answers the cap question only; ``tally`` has one row per round.
    assert (out["recommended"] is not None) is (out["reason"] == "cap")
    assert [row["round"] for row in out["tally"]] == [
        r["n"] for r in (led.data()["rounds"] if led.path.exists() else [])
    ]
    assert all(set(row) == {"round", "findings", "must_fix"} for row in out["tally"])
    assert isinstance(out["reason"], str) and out["reason"]
    if reason is not None:
        assert out["reason"] == reason
    else:
        assert out["reason"] not in ("cap", "unverified", "coderabbit")
    assert {k: out[k] for k in fields} == fields


def test_next_round_coderabbit_wait_follows_the_clock(led: Ledger, mod: ModuleType) -> None:
    """Rule 5 reads the clock: the same ledger answers ``ask-user`` then ``review`` as time passes."""
    led.monkeypatch.setattr(mod, "_now", lambda: NOW)
    _n_coderabbit(46)(led)
    assert led.next()["action"] == "ask-user"
    led.monkeypatch.setattr(mod, "_now", lambda: NOW + timedelta(minutes=36, seconds=1))
    out = led.next()
    assert (out["action"], out["coderabbit_wait"]) == ("review", 599)
    led.monkeypatch.setattr(mod, "_now", lambda: NOW + timedelta(hours=2))
    assert led.next()["coderabbit_wait"] == 0


@pytest.mark.parametrize("retry_at", ["not a date", 12, "2026-12-01T12:05:00"])
def test_next_round_unreadable_retry_time(mod: ModuleType, retry_at: Any) -> None:
    """A retry time that is not ISO 8601 reads as unknown; a naive one is UTC."""
    rnd = {"n": 1, "head": "x", "added": True, "coderabbit": "unavailable", "coderabbit_retry_at": retry_at}
    out = mod._next_action({"version": 1, "rounds": [rnd], "findings": []}, False, False, NOW)
    if retry_at == "2026-12-01T12:05:00":
        assert (out["action"], out["coderabbit_wait"]) == ("review", 300)
    else:
        assert (out["action"], out["reason"], out["coderabbit_wait"]) == ("ask-user", "coderabbit", None)


def test_next_round_corrupt_ledger_exits_2(led: Ledger) -> None:
    led.path.parent.mkdir(parents=True)
    led.path.write_text("{not json", encoding="utf-8")
    assert "corrupt" in led.fail("next-round", code=2)["error"]


@pytest.mark.parametrize("case", sorted(_NEXT_CASES))
def test_next_round_is_read_only(led: Ledger, mod: ModuleType, case: str) -> None:
    led.monkeypatch.setattr(mod, "_now", lambda: NOW)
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


def test_cap_finish_answers_every_ask_user_reason(led: Ledger, mod: ModuleType) -> None:
    led.monkeypatch.setattr(mod, "_now", lambda: NOW)
    _n_coderabbit(46)(led)
    assert led.ok("cap", "--decision", "finish", "--note", "without CodeRabbit")["closed"]["round"] == 1
    assert led.next()["action"] == "done"


@pytest.mark.parametrize("decision", ["finish", "extend"])
@pytest.mark.parametrize("state", ["no-ledger", "fix-pending", "done", "triage"])
def test_cap_requires_ask_user(led: Ledger, decision: str, state: str) -> None:
    builders = {"no-ledger": _n_no_ledger, "fix-pending": _n_fix_pending, "done": _n_clean_round_1, "triage": _n_open}
    builders[state](led)
    before = led.path.read_bytes() if led.path.exists() else None
    err = led.fail("cap", "--decision", decision)
    assert err["action"] == led.next()["action"] != "ask-user"
    assert (led.path.read_bytes() if led.path.exists() else None) == before


@pytest.mark.parametrize("reason", ["unverified", "coderabbit"])
def test_cap_extend_only_answers_the_cap(led: Ledger, mod: ModuleType, reason: str) -> None:
    led.monkeypatch.setattr(mod, "_now", lambda: NOW)
    (_n_unchecked if reason == "unverified" else _n_coderabbit(None))(led)
    before = led.path.read_bytes()
    assert led.fail("cap", "--decision", "extend")["reason"] == reason
    assert led.path.read_bytes() == before


def test_cap_bad_decision_is_a_usage_error(led: Ledger) -> None:
    assert led.fail("cap", "--decision", "maybe")["error"].startswith("usage:")


# ---------------------------------------------------------------------------
# QS-455 — ledgers written before this change (C-8, AC-7)
# ---------------------------------------------------------------------------


@pytest.fixture
def legacy(led: Ledger) -> Ledger:
    """A committed copy of the QS-453 ledger (9 rounds, 61 findings, none of the C-8 keys)."""
    led.path.parent.mkdir(parents=True, exist_ok=True)
    led.path.write_bytes(LEGACY_LEDGER.read_bytes())
    led.commit_ledger()
    return led


def test_legacy_ledger(legacy: Ledger) -> None:
    raw = json.loads(LEGACY_LEDGER.read_text(encoding="utf-8"))
    states = [f["state"] for f in raw["findings"]]
    assert (len(states), states.count("resolved"), states.count("rejected")) == (61, 37, 24)
    assert all("needs_user" not in f for f in raw["findings"])
    assert all(set(r) == {"n", "head", "added"} for r in raw["rounds"])

    shown = legacy.ok("show", "--format", "json")
    assert set(shown) == {"version", "rounds", "findings"}
    assert all(f["needs_user"] is False for f in shown["findings"])
    for rnd, old in zip(shown["rounds"], raw["rounds"], strict=True):
        assert rnd == {
            **old,
            "mode": None,
            "coderabbit_expected": None,
            "verify_mode": None,
            "effects": {},
            "coderabbit": None,
            "coderabbit_retry_at": None,
            "flags": [],
        }
    assert [{k: v for k, v in f.items() if k != "needs_user"} for f in shown["findings"]] == raw["findings"]

    out = legacy.next()
    assert (out["action"], out["round"], out["max"], out["fix"], out["open"]) == ("done", 9, 4, [], [])
    assert legacy.ok("check-round") == {"accepted_unchecked": []}
    table = legacy.ok("show", "--format", "md")
    assert table.startswith("| ID | Round |") and "| F-061 |" in table
    assert legacy.path.read_bytes() == LEGACY_LEDGER.read_bytes()  # loaded, never rewritten
    assert _git(legacy.repo, "status", "--porcelain") == ""


def test_legacy_finding_reopens(legacy: Ledger) -> None:
    """A record without ``needs_user`` re-targets cleanly, then triages by its severity."""
    assert "needs_user" not in legacy.finding("F-001")
    out = legacy.start("--force-full")
    assert (out["round"], out["mode"], out["coderabbit"]) == (10, "full", None)
    res = legacy.add(_obj([_finding(kind="REOPENS", ref="F-001", needs_user=True)]))
    assert res["findings"]["C-1"] == {"id": "F-001", "effect": "reopened"}
    f = legacy.finding("F-001")
    assert (f["state"], f["needs_user"]) == ("open", True)
    assert '"needs_user": false' in f["history"][-1]["note"]  # the default, read from a record without the key
    assert legacy.ok("triage")["user"][0]["bucket"] == "Discuss"
    legacy.set("F-001", "accepted")
    legacy.ok("check-round")
    legacy.commit_ledger()
    assert legacy.next()["action"] == "ask-user"  # round 10 is past the cap of 4


# ---------------------------------------------------------------------------
# QS-455 PR 456, review round 2 — requested rounds (F-017, F-018, F-019)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("flag", "mode", "coderabbit"),
    [("--force-full", "full", None), ("--coderabbit", "coderabbit", "trigger")],
)
def test_start_round_redoes_a_discarded_requested_round(
    led: Ledger, flag: str, mode: str, coderabbit: str | None
) -> None:
    """F-017: a round the user asked for ("Review again" / "CodeRabbit again") and that was
    interrupted before ``add`` is redone as it was opened, not answered ``no-change``."""
    led.round(_obj())
    first = led.start(flag)
    assert (first["round"], first["mode"], first["coderabbit"]) == (2, mode, coderabbit)
    assert led.data()["rounds"][-1]["flags"] == [flag.removeprefix("--")]
    assert led.next()["action"] == "review"  # rule 3: started, never recorded
    redo = led.start()  # the resumed session passes no flag
    assert (redo["status"], redo["discarded"]) == ("new", True)
    assert (redo["round"], redo["mode"], redo["coderabbit"]) == (2, mode, coderabbit)
    assert redo["roster"] == first["roster"]
    assert led.data()["rounds"][-1]["flags"] == [flag.removeprefix("--")]


def test_start_round_redo_of_a_plain_round_is_unchanged(led: Ledger) -> None:
    led.round(_obj())
    _commit(led.repo, "a.py", "two\n")
    assert led.start()["mode"] == "full"
    redo = led.start()
    assert (redo["discarded"], redo["round"], redo["reason"]) == (True, 2, None)
    assert led.data()["rounds"][-1]["flags"] == []


@pytest.mark.parametrize("flag", ["--force-full", "--coderabbit"])
def test_start_round_refuses_a_requested_round_before_the_fix(led: Ledger, flag: str) -> None:
    """F-018: a round requested while the last round's accepted findings are not fixed would
    reopen them as STILL-PRESENT one round later — and skip a should-fix as "late"."""
    led.round(_obj([_finding(severity="should-fix")]), {"F-001": ("accepted", None)})
    before = led.path.read_bytes()
    err = led.fail("start-round", "--head", _head(led.repo), "--lane", LANE, flag)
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
    err = led.fail("start-round", "--head", _head(led.repo), "--lane", LANE, "--force-full")
    assert err["error"] == "round 1 is recorded but not committed"
    assert (err["round"], err["discarded"]) == (1, False)
    assert "next-round" in err["hint"]
    assert led.path.read_bytes() == before
    assert led.next()["action"] == "triage"


def test_start_round_refuses_to_discard_an_uncommitted_cap_answer(led: Ledger) -> None:
    _accepting_rounds(led, 4)
    led.ok("cap", "--decision", "extend")
    err = led.fail("start-round", "--head", _head(led.repo), "--lane", LANE, "--force-full")
    assert err["error"] == "round 4 is recorded but not committed"
    assert led.data()["max_review_rounds"] == 5


# ---------------------------------------------------------------------------
# QS-455 PR 456, review round 3 — F-021
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("extra", ["--coderabbit", "--force-full"])
def test_start_round_fixed_no_commit_passes_the_refusal_with_another_flag(led: Ledger, extra: str) -> None:
    """F-021: a fix declared without a commit is not "not fixed yet", whatever else is asked."""
    led.round(_obj([_finding()]), {"F-001": ("accepted", None)})
    out = led.start("--fixed-no-commit", extra)
    assert (out["status"], out["round"], out["mode"], out["reason"]) == ("new", 2, "full", "fixed without a commit")
    assert out["coderabbit"] == ("trigger" if extra == "--coderabbit" else None)
    assert led.data()["rounds"][-1]["flags"] == sorted(
        {"fixed-no-commit", extra.removeprefix("--")}, key=["force-full", "coderabbit", "fixed-no-commit"].index
    )


def test_start_round_redo_of_a_fixed_no_commit_round_accepts_coderabbit(led: Ledger) -> None:
    """F-021: the flags of an interrupted --fixed-no-commit round are merged, not refused."""
    led.round(_obj([_finding()]), {"F-001": ("accepted", None)})
    led.start("--fixed-no-commit")  # interrupted before add
    redo = led.start("--coderabbit")  # "CodeRabbit again" in the resumed session
    assert (redo["status"], redo["discarded"], redo["round"]) == ("new", True, 2)
    assert (redo["reason"], redo["coderabbit"]) == ("fixed without a commit", "trigger")
    assert led.data()["rounds"][-1]["flags"] == ["coderabbit", "fixed-no-commit"]


# ---------------------------------------------------------------------------
# QS-471 — follow-ups: `followups` (C1), `followup` (C2), the story's
# discovery entries (C3), the ledger's `followups` list (C7)
# ---------------------------------------------------------------------------

STORY_REL = f"docs/stories/QS-{ISSUE}.story.md"
_D1 = "- D-1 — Retry on timeout — the poller in a.py:10 never retries. Free."
_D2 = f"- D-2 — Fix the lock — b.py:3 races. Blocked by #{ISSUE}."


def _story(led: Ledger, *entries: str) -> None:
    """The story with ``entries`` under ``### Found during implementation`` (C3); untracked."""
    text = (
        "# QS-7\n\n## Follow-ups\n\n- a planner's follow-up, not the implement agent's\n\n"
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
    led.ok("check-round")
    led.commit_ledger()


def _fu(led: Ledger) -> dict[str, Any]:
    return led.ok("followups")


def _keys(out: dict[str, Any]) -> list[str]:
    return [c["key"] for c in out["candidates"]]


def _cand(out: dict[str, Any], key: str) -> dict[str, Any]:
    return next(c for c in out["candidates"] if c["key"] == key)


def _record(led: Ledger, key: str, outcome: str, *extra: str) -> dict[str, Any]:
    return led.ok("followup", "--key", key, "--outcome", outcome, *extra)


def _pending(led: Ledger, key: str, title: str, *extra: str) -> dict[str, Any]:
    return _record(led, key, "pending", "--title", title, "--labels", "kind:bug,target:factory", *extra)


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
            "stale": False,
            "record": None,
            "round": 3,
            "severity": "should-fix",
            "where": "a.py:3",
            "note": None,
            "evidence": "a.py:1",
            "reproduces_when": "an input",
        }
    ]


def test_followups_late_survives_a_duplicate(led: Ledger) -> None:
    """R1-02: a later ``duplicate`` note only appends — the decision entry still says late."""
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


def test_followups_excludes_unverified_stop(led: Ledger) -> None:
    """D1: findings fixed earlier but not re-verified (a stop on an unverified round) are not candidates."""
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


def test_followups_stale_closed_is_null(led: Ledger) -> None:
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


def test_followups_lists_story_discoveries(led: Ledger) -> None:
    _story(led, _D1, _D2)
    out = _fu(led)
    assert out["candidates"] == [
        {
            "key": "D-1",
            "kind": "discovery",
            "why": "discovery",
            "title": "Retry on timeout",
            "blocked": False,
            "stale": False,
            "record": None,
            "line": "the poller in a.py:10 never retries",
        },
        {
            "key": "D-2",
            "kind": "discovery",
            "why": "discovery",
            "title": "Fix the lock",
            "blocked": True,
            "stale": False,
            "record": None,
            "line": "b.py:3 races",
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
    wrapped = ["- D-6 — Wrapped", "  without a tail."]
    _story(led, _D1, no_tail, other, dup, dup.replace("Twice", "Again"), *wrapped)
    out = _fu(led)
    assert _keys(out) == ["D-1"]
    assert out["malformed"] == [no_tail, other, dup, dup.replace("Twice", "Again"), "\n".join(wrapped)]


def test_followups_hides_final_records_and_their_group(led: Ledger) -> None:
    _late(led)
    _story(led, _D1, _D2)
    _record(led, "F-001", "filed", "--also", "D-1", "--number", "12")
    out = _fu(led)
    assert _keys(out) == ["D-2"]
    assert [r["key"] for r in out["recorded"]] == ["F-001"]


def test_followups_marks_stale_pending(led: Ledger) -> None:
    _late(led)
    _story(led, _D1, _D2)
    rec = _pending(led, "D-2", "Fix the lock")
    assert _cand(_fu(led), "D-2") == {**_cand(_fu(led), "D-2"), "stale": False, "record": rec}
    _story(led, _D1, f"- ~~{_D2[2:]}~~ Absorbed: done here.")
    d2 = _cand(_fu(led), "D-2")
    assert (d2["stale"], d2["why"], d2["record"], d2["title"], d2["line"]) == (
        True,
        None,
        rec,
        "Fix the lock",
        "b.py:3 races",
    )
    assert _cand(_fu(led), "D-1")["stale"] is False  # another record's keys are untouched


def test_followups_partly_stale_group_is_stale_whole(led: Ledger) -> None:
    """D17: staleness is a property of the record — every key of the group is marked."""
    _late(led)
    _story(led, _D1, _D2)
    _pending(led, "F-001", "Late and lock", "--also", "D-2")
    _story(led, _D1)  # D-2 deleted
    out = _fu(led)
    f1, d2 = _cand(out, "F-001"), _cand(out, "D-2")
    assert (f1["stale"], f1["why"]) == (True, "late-should-fix")  # still qualifies, its record does not
    assert (d2["stale"], d2["why"]) == (True, None)
    assert _cand(out, "D-1")["stale"] is False


@pytest.mark.parametrize("change", ["deleted", "malformed"])
def test_followups_orphaned_record_key_is_stale(led: Ledger, change: str) -> None:
    _late(led)
    _story(led, _D2)
    _pending(led, "D-2", "Lock title")
    _story(led, "- D-2 — Fix the lock — b.py:3 races.") if change == "malformed" else _story(led)
    d2 = _cand(_fu(led), "D-2")
    assert d2 == {
        "key": "D-2",
        "kind": "discovery",
        "why": None,
        "title": "Lock title",
        "blocked": True,
        "stale": True,
        "record": d2["record"],
        "line": None,
    }


def test_followups_orphaned_finding_key_is_stale(led: Ledger) -> None:
    """A finding re-decided by hand, or gone from the ledger, makes its record stale."""
    _late(led)
    _pending(led, "F-001", "Late title")
    data = led.data()
    data["findings"][0]["rejected_by"] = "user"
    led.write(data)
    f1 = _cand(_fu(led), "F-001")
    assert (f1["stale"], f1["why"], f1["title"], f1["where"], f1["blocked"]) == (True, None, "late one", "a.py:3", True)
    data["findings"] = []
    led.write(data)
    f1 = _cand(_fu(led), "F-001")
    assert (f1["stale"], f1["title"], f1["where"], f1["round"]) == (True, "Late title", None, None)


def test_followups_struck_entry_keeps_its_blocked(led: Ledger) -> None:
    _late(led)
    _story(led, _D1, _D2)
    _pending(led, "D-1", "Retry")
    _pending(led, "D-2", "Lock")
    _story(led, f"- ~~{_D1[2:]}~~ Absorbed: x.", f"- ~~{_D2[2:]}~~ Absorbed: y.")
    out = _fu(led)
    assert (_cand(out, "D-1")["blocked"], _cand(out, "D-2")["blocked"]) == (False, True)


def test_followups_no_ledger_no_story(led: Ledger) -> None:
    assert _fu(led) == {"candidates": [], "malformed": [], "closed": None, "recorded": []}
    assert not led.path.exists()


@pytest.mark.parametrize(
    "followups",
    [
        "x",
        [1],
        [{"key": "F-001"}],
        [{"key": "F-001", "also": "D-1", "outcome": "filed", "title": "T"}],
        # Review fix F-002: the keys of a group are strings, and every record has its title.
        [{"key": "D-9", "also": [["x"]], "outcome": "pending", "title": "T"}],
        [{"key": "D-9", "also": [1], "outcome": "pending", "title": "T"}],
        [{"key": "D-9", "also": [], "outcome": "pending"}],
        [{"key": "D-9", "also": [], "outcome": "maybe", "title": "T"}],
    ],
)
def test_followups_malformed_record_list_exits_2(led: Ledger, followups: Any) -> None:
    led.write({"version": 1, "rounds": [], "findings": [], "followups": followups})
    assert led.fail("followups", code=2)["error"].startswith("corrupt ledger: followups")
    assert led.fail("followup", "--key", "F-001", "--outcome", "not-yet", code=2)["error"].startswith(
        "corrupt ledger: followups"
    )


def test_followups_is_read_only(led: Ledger) -> None:
    _late(led)
    _story(led, _D1)
    _pending(led, "D-1", "Retry")
    before = (led.path.read_bytes(), (led.repo / STORY_REL).read_bytes(), _git(led.repo, "status", "--porcelain"))
    _fu(led)
    after = (led.path.read_bytes(), (led.repo / STORY_REL).read_bytes(), _git(led.repo, "status", "--porcelain"))
    assert after == before


# -- followup (C2) ------------------------------------------------------------


def test_followup_needs_a_recorded_round(led: Ledger) -> None:
    _story(led, _D1)
    assert "no recorded round" in led.fail("followup", "--key", "D-1", "--outcome", "not-yet")["error"]
    led.start()
    err = led.fail("followup", "--key", "D-1", "--outcome", "not-yet")
    assert err["error"].startswith("round 1 is started but not recorded")


def test_followup_refuses_while_a_later_round_is_not_recorded(led: Ledger) -> None:
    """Review fix F-012: the last round must be recorded — a started round after recorded ones is refused."""
    _late(led)
    _commit(led.repo, "a.py", "round 4\n")
    led.start()
    err = led.fail("followup", "--key", "F-001", "--outcome", "not-yet")
    assert (err["error"].startswith("round 4 is started but not recorded"), err["round"]) == (True, 4)


@pytest.mark.parametrize("key", ["F-999", "D-9", "nonsense"])
def test_followup_unknown_key_exits_1(led: Ledger, key: str) -> None:
    _late(led)
    _story(led, _D1)
    assert led.fail("followup", "--key", key, "--outcome", "not-yet")["key"] == key
    assert led.fail("followup", "--key", "D-1", "--also", key, "--outcome", "not-yet")["key"] == key


def test_followup_key_in_another_group_exits_1(led: Ledger) -> None:
    _late(led)
    _story(led, _D1, _D2)
    _pending(led, "F-001", "Group A", "--also", "D-1")
    err = led.fail("followup", "--key", "D-2", "--also", "D-1", "--outcome", "not-yet")
    assert (err["key"], err["record"]) == ("D-1", "F-001")
    err = led.fail("followup", "--key", "D-2", "--also", "F-001", "--outcome", "not-yet")
    assert (err["key"], err["record"]) == ("F-001", "F-001")  # a main key cannot move
    assert "repeats" in led.fail("followup", "--key", "D-2", "--also", "D-2", "--outcome", "not-yet")["error"]
    assert "twice" in led.fail("followup", "--key", "D-2", "--also", "D-1,D-1", "--outcome", "not-yet")["error"]


@pytest.mark.parametrize("missing", ["--title", "--labels"])
def test_followup_pending_requires_title_and_labels(led: Ledger, missing: str) -> None:
    _late(led)
    args = {"--title": "T", "--labels": "kind:bug"}
    del args[missing]
    flat = [x for kv in args.items() for x in kv]
    assert missing in led.fail("followup", "--key", "F-001", "--outcome", "pending", *flat)["error"]


def test_followup_pending_title_unique(led: Ledger) -> None:
    _late(led)
    _story(led, _D1)
    _record(led, "F-001", "not-yet", "--title", "Same title")
    err = led.fail("followup", "--key", "D-1", "--outcome", "pending", "--title", "Same title", "--labels", "x")
    assert err["record"] == "F-001"
    assert _pending(led, "D-1", "Other title")["title"] == "Other title"
    assert _pending(led, "D-1", "Other title")["title"] == "Other title"  # its own title is no clash


def test_followup_filed_requires_number(led: Ledger) -> None:
    _late(led)
    assert "--number" in led.fail("followup", "--key", "F-001", "--outcome", "filed")["error"]
    assert _record(led, "F-001", "filed", "--number", "31")["issue"] == 31


def test_followup_omitted_title_keeps_the_record_s(led: Ledger) -> None:
    _late(led)
    _pending(led, "F-001", "Exact title")
    rec = _record(led, "F-001", "failed", "--reason", "rate limit")
    assert (rec["title"], rec["labels"], rec["reason"]) == (
        "Exact title",
        "kind:bug,target:factory",
        "rate limit",
    )
    _story(led, _D1)
    assert _record(led, "D-1", "not-yet") == {
        "key": "D-1",
        "also": [],
        "title": "Retry on timeout",  # a new record's title defaults to its main key's
        "labels": None,
        "outcome": "not-yet",
        "issue": None,
        "reason": None,
        "blocked": False,
    }


def test_followup_also_key_targets_its_record_main_key_kept(led: Ledger) -> None:
    _late(led)
    _story(led, _D1)
    _pending(led, "F-001", "Group", "--also", "D-1")
    rec = _record(led, "D-1", "filed", "--number", "40")
    assert (rec["key"], rec["also"], rec["outcome"], rec["issue"]) == ("F-001", ["D-1"], "filed", 40)
    assert len(led.data()["followups"]) == 1


def test_followup_regroup_shrink_then_write(led: Ledger) -> None:
    _late(led)
    _story(led, _D1, _D2)
    _pending(led, "F-001", "Group A", "--also", "D-1")
    assert led.fail("followup", "--key", "D-2", "--also", "D-1", "--outcome", "not-yet")["record"] == "F-001"
    shrunk = _pending(led, "F-001", "Group A", "--also", "")
    assert shrunk["also"] == []
    rec = _pending(led, "D-2", "Group B", "--also", "D-1")
    assert (rec["key"], rec["also"]) == ("D-2", ["D-1"])
    assert [r["key"] for r in led.data()["followups"]] == ["F-001", "D-2"]


@pytest.mark.parametrize("outcome", ["dropped", "failed"])
def test_followup_dropped_requires_reason(led: Ledger, outcome: str) -> None:
    _late(led)
    assert "--reason" in led.fail("followup", "--key", "F-001", "--outcome", outcome)["error"]
    assert "--reason" in led.fail("followup", "--key", "F-001", "--outcome", outcome, "--reason", " ")["error"]
    assert _record(led, "F-001", outcome, "--reason", "why")["reason"] == "why"


def test_followup_failed_requires_reason(led: Ledger) -> None:
    _late(led)
    _pending(led, "F-001", "T")
    assert "--reason" in led.fail("followup", "--key", "F-001", "--outcome", "failed")["error"]
    assert led.data()["followups"][0]["outcome"] == "pending"


def test_followup_group_blocked_if_any_item_is(led: Ledger) -> None:
    _late(led)
    _story(led, _D1, _D2, _D1.replace("D-1", "D-3").replace("Retry on timeout", "Third"))
    assert _record(led, "D-1", "not-yet", "--also", "D-3")["blocked"] is False
    assert _record(led, "D-2", "not-yet")["blocked"] is True
    assert _pending(led, "F-001", "T")["blocked"] is True


def test_followup_final_group_is_not_rewritten(led: Ledger) -> None:
    _late(led)
    _story(led, _D1, _D2)
    _record(led, "F-001", "dropped", "--also", "D-1", "--reason", "cosmetic")
    before = led.path.read_bytes()
    for key in ("F-001", "D-1"):
        err = led.fail("followup", "--key", key, "--outcome", "pending", "--title", "T", "--labels", "x")
        assert (err["record"], err["outcome"]) == ("F-001", "dropped")
    assert led.fail("followup", "--key", "D-2", "--also", "D-1", "--outcome", "not-yet")["record"] == "F-001"
    assert led.path.read_bytes() == before


def test_followup_pending_and_failed_are_rewritten_with_their_group(led: Ledger) -> None:
    _late(led)
    _story(led, _D1, _D2)
    _pending(led, "F-001", "First", "--also", "D-1")
    _record(led, "D-1", "failed", "--reason", "auth")
    rec = _pending(led, "F-001", "Second", "--also", "D-1,D-2")
    assert (rec["title"], rec["also"], rec["outcome"], rec["reason"]) == ("Second", ["D-1", "D-2"], "pending", None)
    assert _record(led, "D-2", "filed", "--number", "5")["also"] == ["D-1", "D-2"]  # omitted --also keeps it


def test_followup_accepts_a_stale_key_of_its_record(led: Ledger) -> None:
    _late(led)
    _story(led, _D1)
    _pending(led, "D-1", "Retry")
    _story(led)
    assert _record(led, "D-1", "dropped", "--reason", "no longer qualifies")["outcome"] == "dropped"
    assert _fu(led)["candidates"] == [_cand(_fu(led), "F-001")]


def test_followup_writes_only_the_ledger(led: Ledger) -> None:
    _late(led)
    _story(led, _D1)
    story = (led.repo / STORY_REL).read_bytes()
    _pending(led, "D-1", "Retry")
    status = sorted(line.strip() for line in _git(led.repo, "status", "--porcelain").splitlines())
    assert status == [f"?? {STORY_REL}", f"M {LEDGER_REL}"]
    assert (led.repo / STORY_REL).read_bytes() == story


# -- the loop with follow-up records (AC-3) -------------------------------------


def test_followups_commit_keeps_done(led: Ledger) -> None:
    _late(led)
    assert led.next()["action"] == "done"
    _pending(led, "F-001", "T")
    led.commit_ledger()
    assert led.next()["action"] == "done"
    _record(led, "F-001", "filed", "--number", "9")
    led.commit_ledger()
    assert led.next()["action"] == "done"


def test_followups_dirty_ledger_returns_to_done(led: Ledger) -> None:
    _late(led)
    _record(led, "F-001", "not-yet")
    assert led.next()["action"] == "triage"
    assert led.ok("triage") == {"round": 3, "applied": [], "user": []}
    led.ok("check-round")
    led.commit_ledger()
    assert led.next()["action"] == "done"
    assert led.data()["followups"][0]["outcome"] == "not-yet"


def test_followups_dirty_ledger_after_stop_is_done(led: Ledger) -> None:
    _accepting_rounds(led, 4)
    led.ok("cap", "--decision", "finish")
    led.commit_ledger()
    _record(led, "F-004", "not-yet")
    assert led.next()["action"] == "done"


def test_followups_dirty_ledger_start_round_refuses_and_keeps(led: Ledger) -> None:
    _late(led)
    _record(led, "F-001", "not-yet")
    err = led.fail("start-round", "--head", _head(led.repo), "--lane", LANE, "--force-full")
    assert err["error"] == "round 3 is recorded but not committed"
    assert led.data()["followups"][0]["key"] == "F-001"


@pytest.mark.parametrize("writer", ["triage", "cap"])
def test_followups_survive_triage_and_cap(led: Ledger, writer: str) -> None:
    """C7: every writer edits the loaded dict in place — the list survives."""
    records = [{"key": "F-009", "also": [], "outcome": "not-yet", "title": "T"}]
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


# -- review fixes, round 1 (PR 478) ---------------------------------------------


def test_fix_f001_followup_key_must_stay_in_its_group(led: Ledger) -> None:
    """F-001: ``--key`` names a key of the group it writes — a new ``--also`` cannot leave it out."""
    _late(led)
    _story(led, _D1, _D2)
    _pending(led, "F-001", "Group", "--also", "D-1")
    before = led.path.read_bytes()
    err = led.fail("followup", "--key", "D-1", "--also", "D-2", "--outcome", "not-yet")
    assert (err["key"], err["record"]) == ("D-1", "F-001")
    assert led.path.read_bytes() == before
    assert _record(led, "D-1", "not-yet", "--also", "D-1,D-2")["also"] == ["D-1", "D-2"]


def test_fix_f003_a_story_that_is_not_utf8_is_an_error_object(led: Ledger) -> None:
    _late(led)
    path = led.repo / STORY_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"### Found during implementation\n\n- D-1 \xff\n")
    assert "not valid UTF-8" in led.fail("followups")["error"]
    assert "not valid UTF-8" in led.fail("followup", "--key", "F-001", "--outcome", "not-yet")["error"]


def test_fix_f006_a_round_after_the_stop_ends_unfixed_at_stop(led: Ledger) -> None:
    """F-006: a round recorded after a stop ends the stop's candidates — that loop fixes or re-checks them."""
    _accepting_rounds(led, 4)
    led.ok("cap", "--decision", "finish", "--note", "stop")
    led.commit_ledger()
    rec = _pending(led, "F-004", "Unfixed")
    led.commit_ledger()
    led.round(_obj([], [_check("F-004", "STILL-PRESENT")]), {"F-004": ("accepted", None)}, "--force-full")
    out = _fu(led)
    assert out["closed"] is None
    f4 = _cand(out, "F-004")
    assert (f4["stale"], f4["why"], f4["record"]) == (True, None, rec)


def test_fix_f011_late_should_fix_reads_the_latest_decision(led: Ledger) -> None:
    """F-011: a finding default-skipped late, then re-decided as a plain skip, is no longer a candidate."""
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


# -- review fixes, round 2 (PR 478) ---------------------------------------------


def test_fix_f015_fenced_heading_and_second_section(led: Ledger) -> None:
    """F-015: a heading quoted in a code fence is not the section; every real section is read."""
    text = (
        "# QS-7\n\n```markdown\n### Found during implementation\n\n- D-7 — Example — in a fence. Free.\n```\n\n"
        "## Follow-ups\n\n### Found during implementation\n\n" + _D1 + "\n\n## Other\n\n"
        "### Found during implementation\n\n" + _D2 + "\n"
    )
    path = led.repo / STORY_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    out = _fu(led)
    assert (_keys(out), out["malformed"]) == (["D-1", "D-2"], [])


# ---------------------------------------------------------------------------
# QS-479 — the convergence brakes: check rounds (C1, C2, C8), the cap (C3,
# C4), a late round without a must-fix, and the QS-471 replay
# ---------------------------------------------------------------------------

QS471_LEDGER = REPO_ROOT / "docs" / "stories" / "QS-471.review_ledger.json"
_DOC = "docs/x.md"
_TEMPLATE = "scripts/qs/agent_templates/x.md.j2"
_PINNING_TEST = "tests/qs/agents/test_x.py"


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
    "doc-test-is-code": (3, True, (_TEMPLATE, "tests/qs/docs/test_x.py"), (), "delta", None),
    "fixed-no-commit-pinning-test": (
        3,
        True,
        (_DOC, _PINNING_TEST),
        ("--fixed-no-commit",),
        "full",
        "fixed without a commit",
    ),
    "text-and-code": (3, True, (_DOC, _TEMPLATE, "a.py"), (), "delta", None),
    "other-test-is-code": (3, True, (_DOC, "tests/qs/test_x.py"), (), "delta", None),
    "prefix-is-a-directory": (3, True, ("docs.py",), (), "delta", None),
    "nothing-accepted": (3, False, (_DOC,), (), "delta", None),
    "round-2": (2, True, (_DOC,), (), "full", None),
    "force-full": (3, True, (_DOC,), ("--force-full",), "full", "forced"),
    "coderabbit": (3, True, (_DOC,), ("--coderabbit",), "check", "text-only change"),
    "round-4": (4, True, (_DOC,), (), "check", "text-only change"),
    "fixed-no-commit": (3, True, (), ("--fixed-no-commit",), "check", "fixed without a commit"),
    "fixed-no-commit-text": (3, True, (_DOC,), ("--fixed-no-commit",), "check", "fixed without a commit"),
    "fixed-no-commit-coderabbit": (
        3,
        True,
        (),
        ("--fixed-no-commit", "--coderabbit"),
        "check",
        "fixed without a commit",
    ),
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
        assert out["roster"] == ([_RABBIT] if "--coderabbit" in flags else [])
        assert out["coderabbit"] == ("trigger" if "--coderabbit" in flags else None)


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
    _git(led.repo, "checkout", "-q", "main")
    _commit(led.repo, "docs/y.md", "main\n")
    _git(led.repo, "merge", "-q", "--no-ff", "-m", "merge side", "side")
    out = led.start(*flags)
    assert out["mode"] == "full"
    assert out["reason"] == ("fixed without a commit" if flags else "merge commit since base")


def test_text_only_reads_the_changed_paths(led: Ledger, mod: ModuleType) -> None:
    """C2: every changed path is text; a git error or no changed path is "not text-only"."""
    ctx = mod._Ctx(led.repo, ISSUE)
    base = _head(led.repo)
    assert mod._text_only(ctx, base, base) is False  # no changed path
    assert mod._text_only(ctx, base, base, empty=True) is True  # C8: nothing changed counts as text
    assert mod._text_only(ctx, "0" * 40, base) is False  # git cannot tell
    assert mod._text_only(ctx, "0" * 40, base, empty=True) is False
    doc = _commit(led.repo, "docs/é x.md", "text\n")  # a path git would quote
    assert mod._text_only(ctx, base, doc) is True
    assert mod.TEXT_PREFIXES == ("docs/", "scripts/qs/agent_templates/")  # review fix F-001: no test folder
    assert mod._text_only(ctx, doc, _commit(led.repo, _PINNING_TEST, "assert True\n")) is False
    doc = _head(led.repo)
    _commit(led.repo, LEDGER_REL, "{}\n")  # the ledger is excluded, here as everywhere
    assert mod._text_only(ctx, doc, _head(led.repo)) is False
    assert mod._text_only(ctx, base, _commit(led.repo, "a.py", "code\n")) is False
    _git(led.repo, "mv", "a.py", "docs/a.md")  # a rename out of the code is a code change
    _git(led.repo, "commit", "-q", "-m", "rename")
    assert mod._text_only(ctx, doc, _head(led.repo)) is False


def test_check_round_reopens_a_fix_that_did_not_land(led: Ledger) -> None:
    """AC-3: a check round is a round like any other — ``STILL-PRESENT`` reopens the finding."""
    _before_round(led, 3, accepted=True)
    _commit(led.repo, _DOC, "the fix\n")
    assert led.start()["mode"] == "check"
    out = led.ok("add", "--keys", "", stdin=_obj([], [_check("F-001", "STILL-PRESENT")]))
    assert out == {"findings": {}, "checks": {"F-001": "reopened"}}
    assert led.finding("F-001")["state"] == "open"
    assert led.ok("triage")["applied"] == [{"id": "F-001", "bucket": "Blocking", "to": "accepted", "by": "auto"}]
    assert led.finding("F-001")["decided_round"] == 3
    led.ok("check-round")
    led.commit_ledger()
    assert led.next()["action"] == "fix-then-review"
    _commit(led.repo, _DOC, "the fix, again\n")
    again = led.start()  # accepted again in round 3: a check round can follow a check round
    assert (again["round"], again["mode"]) == (4, "check")
    led.add(_obj([], [_check("F-001")]))
    led.commit_ledger()
    assert led.next()["action"] == "done"


def test_cap_extend_needs_an_open_must_fix(led: Ledger) -> None:
    """AC-4 / C4, D7: without a ``must-fix`` waiting for its fix the cap is not extended."""
    _n_at_cap_without_must_fix(led)
    nxt = led.next()
    assert (nxt["action"], nxt["reason"], nxt["recommended"]) == ("ask-user", "cap", "finish")
    before = led.path.read_bytes()
    err = led.fail("cap", "--decision", "extend")
    assert err == {"error": "extend needs an open must-fix", "recommended": "finish", "fix": ["F-004"]}
    assert led.path.read_bytes() == before
    assert led.ok("cap", "--decision", "finish", "--note", "no must-fix")["closed"]["round"] == 4


def test_cap_extend_is_accepted_with_an_open_must_fix(led: Ledger) -> None:
    _accepting_rounds(led, 4)
    assert led.next()["recommended"] == "extend"
    assert led.ok("cap", "--decision", "extend") == {"decision": "extend", "max_review_rounds": 5}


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
    led.ok("check-round")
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
        led.ok("check-round")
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
    assert led.finding("F-018")["rejected_by"] == "user"  # asked in round 2, "skip" first (D15)
    assert [led.finding(fid)["state"] for fid in ("F-021", "F-022")] == ["rejected", "rejected"]  # never asked (D6)

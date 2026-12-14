#!/usr/bin/env python3
"""The quality gate: the one place tests, lint, type checks and coverage are run.

Usage:
    python scripts/qs/quality_gate.py --impacted
    python scripts/qs/quality_gate.py --quick PATH [PATH ...]
    python scripts/qs/quality_gate.py
    python scripts/qs/quality_gate.py --ci JOB [--shard N] [--artifacts DIR] [--branch B]
    python scripts/qs/quality_gate.py --lane-check [--branch B]
    python scripts/qs/quality_gate.py --seed-testmon [--detached]
    python scripts/qs/quality_gate.py --adopt-testmon PATH

Modes:
    --impacted               The local pre-commit gate. Runs the tests testmon
                             selects for the change set, requires 100% coverage
                             of the changed lines (diff-cover), and runs what the
                             change set can break and testmon cannot see: ruff,
                             mypy and translations, the doc-drift check, and,
                             after the product tail, the harness tests' run
                             (testmon env `harness`) when the change set calls
                             for it.
    --quick PATH [PATH ...]  The cited test paths (files, directories or node
                             ids) only, no coverage. For iterating on a test.
    (no argument)            Everything CI checks on the tree, in one process:
                             lint, type check, translations, the product suite
                             at 100% coverage, then the harness tests
                             (`tests/qs`) in their own run. No shortcut of any
                             kind.
    --ci JOB                 One job of `.github/workflows/pr-quality.yml`:
                             lint, typecheck, shard (with --shard N), harness,
                             aggregate, doc-drift. --artifacts DIR is where a shard writes
                             its coverage data, JUnit report and test count, and
                             where aggregate reads them (default: the repo root).
    --lane-check             The lane declaration of the task's issue against
                             the change set. --branch names the task branch on a
                             detached checkout (CI).
    --seed-testmon           Build a new .testmondata with `pytest --testmon`
                             (no coverage, no verdict) beside the current one,
                             the product's tests (env `default`) then the
                             harness's (env `harness`), and replace it when the
                             product run succeeds. finish-task
                             runs it on main with --detached.
    --adopt-testmon PATH     Replace .testmondata with a copy of the baseline at
                             PATH, when that one is usable and no seed runs
                             here. finish-task runs it on main with the
                             worktree's baseline.

`--ci` and the no-argument run are a dumb path: fixed commands in a fixed
order, each with its own output and exit code. They never look at the change
set to decide what to run, use no cache and no testmon, so a shortcut that
goes wrong locally cannot turn CI green.

Exit codes:
    0 = pass
    1 = a check failed (the dumb path exits with the failing command's code)
    2 = argument error
    3 = --impacted, --seed-testmon: testmon / diff-cover not importable
    4 = --seed-testmon: the baseline was replaced, but the harness tests' run
        was red (it is not a failure of the seed: the product's baseline is in)
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import fcntl
import functools
import json
import os
import re
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, NamedTuple

# A sibling module, found because the script directory is on `sys.path`. It
# owns path classification and the lane truth table. Standard library only,
# like everything this file imports at load time: two CI jobs run the gate on
# a bare interpreter.
import targets

# Resolve paths relative to repo root
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
SRC_DIR = REPO_ROOT / "custom_components" / "quiet_solar"
TESTS_DIR = REPO_ROOT / "tests"
VENV_BIN = REPO_ROOT / "venv" / "bin"
STRINGS_JSON = SRC_DIR / "strings.json"
TRANSLATIONS_EN = SRC_DIR / "translations" / "en.json"

# The interpreter every tool runs under. Locally that is the repo venv,
# whatever Python launched the gate; a CI runner has no `venv/`, and there
# the interpreter running the gate is the one the job installed the tools in.
VENV_PYTHON = str(VENV_BIN / "python") if (VENV_BIN / "python").exists() else sys.executable

# What the lint and type checks cover, relative to the repo root: ruff and
# mypy run on the product and on every factory Python file (a guard test in
# `tests/test_quality_gate.py` keeps that true); only the coverage requirement
# stops at the product. An entry ending in `/` is a directory, any other a file.
PRODUCT_PACKAGE = "custom_components/quiet_solar/"
LINT_TARGETS = ("custom_components/quiet_solar/", "scripts/", "tests/qs/", "tests/test_quality_gate.py")


# diff-cover runs through the interpreter, like ruff and mypy: a CI runner
# has no `venv/bin`, only the interpreter the tools were installed into.
_DIFF_COVER_CMD = [VENV_PYTHON, "-m", "diff_cover.diff_cover_tool"]


def _ruff_cmd(*args: str) -> list[str]:
    """A ruff command over `LINT_TARGETS`: the one CI runs and the one `--impacted` runs."""
    return [VENV_PYTHON, "-m", "ruff", *args, *LINT_TARGETS]


def _mypy_cmd() -> list[str]:
    """The mypy command over `LINT_TARGETS`, shared by CI and `--impacted`."""
    return [VENV_PYTHON, "-m", "mypy", *LINT_TARGETS]


def _in_lint_targets(p: str) -> bool:
    """True iff repo-relative path `p` lies under a directory entry of `LINT_TARGETS` or is a file entry."""
    return any(p.startswith(t) if t.endswith("/") else p == t for t in LINT_TARGETS)


def _run(cmd: list[str], cwd: str | None = None, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    """Run a subprocess, capturing stdout/stderr.

    `timeout` (QS-276 review-fix S1) bounds calls on the inner-loop hot
    path (e.g. the `--impacted` `git fetch`): a hung/slow remote (VPN
    drop, dead SSH host) must not block the sub-15s gate indefinitely. A
    timeout is surfaced as a non-zero `CompletedProcess` (returncode
    124, matching the shell convention) rather than a raised
    `TimeoutExpired`, so callers handle it via the normal returncode
    path. Callers that omit `timeout` keep the original unbounded
    behavior.

    QS-276 review-fix SF1: pins `encoding="utf-8", errors="replace"`
    (matching `_stream_pytest`) so non-ASCII output from git / diff-cover
    can't raise `UnicodeDecodeError` under `LANG=C` / `LC_ALL=POSIX` and
    bypass the normal return-code handling.

    QS-276 review-fix MF1 (#04): a missing executable (e.g. the venv
    interpreter absent on a CI runner) is surfaced as returncode 127
    (shell "command not found"), NOT a raised `FileNotFoundError`. This
    lets the tooling probes (`_impacted_tooling_available`,
    `_testmon_available`, `_has_xdist`) degrade to "unavailable" → the
    integration tests skip cleanly instead of erroring.
    """
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            cwd=cwd or str(REPO_ROOT),
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        # NH1: preserve any partial output captured before the timeout —
        # it aids diagnosis. `exc.stdout`/`.stderr` may be bytes (decode),
        # str (already decoded), or None.
        out = _decode_maybe(exc.stdout)
        err = _decode_maybe(exc.stderr)
        timeout_note = f"timed out after {timeout}s"
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=124,
            stdout=out,
            # SF-C (#04): use `err.strip()` so a whitespace-only stderr is
            # treated as empty and doesn't inject a leading blank line.
            stderr=f"{err}\n{timeout_note}".strip() if err.strip() else timeout_note,
        )
    except FileNotFoundError as exc:
        # MF1: executable not found — degrade to a non-zero result so
        # callers handle it via the normal return-code path (probes treat
        # 127 as "tool unavailable").
        return subprocess.CompletedProcess(args=cmd, returncode=127, stdout="", stderr=str(exc))


def _decode_maybe(value: bytes | str | None) -> str:
    """Return `value` as text — decode bytes (utf-8/replace), pass through str, "" for None."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value


def _emit(name: str, line: str) -> None:
    """Write a gate-prefixed line to stderr.

    Used by every gate so its log output is line-prefixed exactly once.
    """
    print(f"[{name}] {line.rstrip()}", file=sys.stderr)


_HAS_XDIST_CACHE: bool | None = None

# The probe runs inside VENV_PYTHON's interpreter so we check the same
# site-packages pytest will use, not the orchestrator's. Using a triple-quoted
# `-c` body keeps the cmd line shell-safe (no shell parsing involved — we pass
# argv directly to subprocess).
_XDIST_PROBE = "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('xdist') else 1)"


def _has_xdist() -> bool:
    """Return True when `pytest-xdist` is importable from `VENV_PYTHON`'s site-packages.

    Probes the venv interpreter via subprocess rather than the orchestrator
    process. The orchestrator may be a different Python (system, pyenv shim,
    Claude harness runtime, etc.) than the venv that pytest will actually be
    launched against — an in-process `find_spec` would lie in both directions.

    Cached after the first call via `_HAS_XDIST_CACHE` to avoid repeated probes.
    """
    global _HAS_XDIST_CACHE  # noqa: PLW0603 — module-level cache
    if _HAS_XDIST_CACHE is None:
        result = _run([VENV_PYTHON, "-c", _XDIST_PROBE])
        _HAS_XDIST_CACHE = result.returncode == 0
    return _HAS_XDIST_CACHE


def _pytest_workers() -> str | None:
    """`"auto"` for `pytest -n` when `pytest-xdist` is in the venv, else None (serial)."""
    return "auto" if _has_xdist() else None


# At or below this many collected tests, `check_pytest_files` runs
# single-process — xdist's per-worker whole-target collection costs more
# than the parallelism saves.
#
# 50 is a deliberately conservative constant, not a tuned value. Supporting
# measurements (10 cores): 43 tests → serial 11.5 s vs xdist 16.8 s (pytest
# phase); 35 real-HA tests → serial 6.34 s vs xdist 6.78 s (i.e. serial is at
# worst neutral there). Above the threshold nothing changes.
_SERIAL_MAX_TESTS = 50


def _resolve_files_workers(count: int | None) -> str | None:
    """Worker count for `check_pytest_files`, or None for single-process.

    | Condition                    | Result             |
    | ---------------------------- | ------------------ |
    | xdist unavailable            | serial             |
    | `count is None` (unknown)    | `-n auto`          |
    | `count <= _SERIAL_MAX_TESTS` | serial (fast path) |
    | otherwise                    | `-n auto`          |

    Emits the fast-path rationale on stderr directly rather than via `_emit`
    (which would double-prefix).
    """
    workers = _pytest_workers()
    if workers is None:
        return None
    if count is not None and count <= _SERIAL_MAX_TESTS:
        sys.stderr.write(f"[pytest] {count} tests <= {_SERIAL_MAX_TESTS} - single-process (skipping xdist spin-up)\n")
        sys.stderr.flush()
        return None
    return workers


def _pytest_env() -> dict[str, str]:
    """Return the env mapping for the main pytest subprocess.

    Adds `COVERAGE_CORE=sysmon` on top of the parent env so coverage uses
    the faster `sys.monitoring` core on Python 3.12+.
    """
    return {**os.environ, "COVERAGE_CORE": "sysmon"}


_PROGRESS_CHARS = ".FEsxX"
_XDIST_PREFIX_RE = re.compile(r"^\[gw\d+\]\s*")
_PERCENT_SUFFIX_RE = re.compile(r"\s*\[\s*\d+%\]\s*$")
# QS-290 (S-5): under `-o console_output_style=count` pytest replaces the
# `[NN%]` suffix with `[<current>/<total>]` (space-padded to align, e.g.
# `[ 69/682]`) — in BOTH serial and xdist mode under `-q`, and reporting the
# SELECTED total under deselection. `_clean_pytest_line` must strip this shape
# too: otherwise a progress line stops being "all progress characters" and
# both the mid-run tally and `_parse_pytest_output` silently under-count.
# Only the TOTAL is captured: the leading `current` is non-capturing (review-fix
# #01 nice-to-have 14) so a future edit cannot silently shift the group index the
# denominator is read from.
_COUNT_SUFFIX_RE = re.compile(r"\s*\[\s*(?:\d+)\s*/\s*(\d+)\s*\]\s*$")

# QS-290 `total_tests` sentinel meaning "unknown
# — learn the denominator from the run's own `[N/M]` output". A negative value is
# impossible as a real test count, so it can never collide with a genuine 0
# (which means "this target really has no tests" and IS authoritative). Kept as a
# sentinel value rather than a second parameter: four reviewers rejected
# re-splitting the one-parameter design.
_LEARN_FROM_STREAM = -1
# S2: track xfailed/xpassed/skipped as separate keys; recognize the
# `error`/`errors` singular/plural collapse on the parser side.
_COUNT_RE = re.compile(r"(\d+) (passed|failed|errors?|skipped|xfailed|xpassed)")
# S3: anchor summary parsing to pytest's canonical timing suffix `in <N.NNN>s`
# to avoid misclassifying noise lines like `"5 passed checks remaining"` as
# the summary. The token must appear after the counts on the same line.
_SUMMARY_TIMING_RE = re.compile(r"\bin [\d.]+\s*s\b")

# Counts dict shape used across parser, mid-run tally, and final summary.
_COUNT_KEYS: tuple[str, ...] = ("passed", "failed", "errors", "skipped", "xfailed", "xpassed")


def _new_count_dict() -> dict[str, int]:
    """Return a fresh zero-filled counts dict matching `_COUNT_KEYS`."""
    return {k: 0 for k in _COUNT_KEYS}


def _clean_pytest_line(line: str) -> str:
    """Strip the xdist worker prefix and the trailing progress suffix from a
    pytest stdout line.

    Both suffix shapes are handled: `[NN%]` (pytest's default
    `console_output_style=progress`) and `[N/M]` (the `count` style the
    `--impacted` pass now requests — QS-290 S-5).
    """
    line = _XDIST_PREFIX_RE.sub("", line)
    line = _PERCENT_SUFFIX_RE.sub("", line)
    line = _COUNT_SUFFIX_RE.sub("", line)
    return line.rstrip()


def _parse_pytest_output(text: str) -> dict[str, int]:
    """Parse pytest -q stdout into pass/fail/error/skip/xfailed/xpassed counts.

    Counts dotted-progress characters (`.FEsxX`) across the full output AND
    parses the final `N passed, M failed, …` summary line. The summary
    line, when present, is authoritative; otherwise the per-character
    tally is returned.

    Only lines containing the canonical `in <duration>s` timing suffix are
    treated as summary candidates — this anchors against noise lines such as
    `"5 passed checks remaining"` that would otherwise overwrite the true
    summary if they happened to appear later in the stream.

    `x`/`X` in the progress stream map to `xfailed`/`xpassed` rather than
    `skipped`, matching pytest's actual semantics.

    This parser is output-mode-agnostic — it handles sequential `-q`,
    sequential `-q --cov`, and xdist `-n auto -q` output uniformly.
    """
    tally = _new_count_dict()
    summary: dict[str, int] | None = None

    for raw in text.splitlines():
        cleaned = _clean_pytest_line(raw)
        if not cleaned:
            continue

        # Progress line — characters only.
        if all(c in _PROGRESS_CHARS for c in cleaned):
            tally["passed"] += cleaned.count(".")
            tally["failed"] += cleaned.count("F")
            tally["errors"] += cleaned.count("E")
            tally["skipped"] += cleaned.count("s")
            tally["xfailed"] += cleaned.count("x")
            tally["xpassed"] += cleaned.count("X")
            continue

        # Authoritative summary line — last match wins. S3: require pytest's
        # canonical "in <duration>s" timing token so we never misclassify a
        # log line that happens to mention "N passed" as a summary.
        if not _SUMMARY_TIMING_RE.search(cleaned):
            continue
        matches = _COUNT_RE.findall(cleaned)
        if matches:
            local = _new_count_dict()
            for n, label in matches:
                value = int(n)
                if label == "passed":
                    local["passed"] = value
                elif label == "failed":
                    local["failed"] = value
                elif label in ("error", "errors"):
                    local["errors"] = value
                elif label == "skipped":
                    local["skipped"] = value
                elif label == "xfailed":
                    local["xfailed"] = value
                elif label == "xpassed":
                    local["xpassed"] = value
            summary = local

    return summary if summary is not None else tally


# pytest prints `N tests collected` normally, and `S/N tests collected
# (D deselected)` whenever anything deselects — a `-k`/`-m` in `pytest.ini`'s
# `addopts` (a `slow` marker is already declared here) or a
# `pytest_collection_modifyitems` hook. Both forms verified against real pytest.
# The optional leading group captures the SELECTED count, which is what actually
# runs and therefore the only count the worker decision may use.
#
# ANCHORED at column 0 and matched against the stripped line. Both halves
# matter: without the optional `S/` group the deselection form was unparseable,
# so the probe returned None, `_resolve_files_workers` always answered
# `-n auto`, and the serial fast path silently stopped existing. But an
# UNANCHORED search is equally unsafe in the other direction — `--collect-only`
# echoes parametrized test IDs, and an id embedding this shape (verified:
# a param value of `"12/340 tests collected (328 deselected)"`) would be parsed
# as the summary and yield 12 for a 3-test file. Real ids always begin with the
# file path, so anchoring is immune.
_COLLECTED_RE = re.compile(r"^(?:(\d+)/)?(\d+) tests? collected")

# pytest's exit code for "no tests were collected" — a KNOWN zero, not a failure.
_PYTEST_RC_NO_TESTS = 5

# Bound the collect-only probe, matching `_FETCH_TIMEOUT_SECONDS` /
# `_DIFF_COVER_TIMEOUT_SECONDS`: nothing on the inner-loop hot path may block
# indefinitely. Generous, since a cold whole-tree collection legitimately takes
# 3-6 s; expiry degrades to "unknown" (`-n auto`), never to a wrong count.
_COLLECT_TIMEOUT_SECONDS = 60.0

# Bound for reaping an already-killed probe. Short: the child is dead, so this
# only waits on pipes a grandchild might still hold.
_COLLECT_REAP_TIMEOUT_SECONDS = 5.0


def _collect_test_count(targets: list[str], *extra: str) -> int | None:
    """Return the number of tests `pytest --collect-only -q` finds under `targets`.

    `extra` are the flags of the invocation the count is for: a product run
    passes `--ignore=tests/qs`, a harness run `--confcutdir=tests/qs` (QS-547).

    QS-290 (S-1): extracted from `_stream_pytest` so ONE probe can serve
    two consumers — the progress denominator AND the xdist-or-serial worker
    decision in `check_pytest_files`.

    Returns `None` — explicitly NOT 0 — when the count is unknown, because
    `None` must degrade to `-n auto` while `0` is an authoritative count that
    takes the serial fast path. Unknown means:

    - the count line is absent (an unexpected pytest output format);
    - **the probe timed out** — every other inner-loop subprocess here is
      bounded (`_run`'s `timeout`, used for `git fetch` and diff-cover), so an
      unbounded collection could block the sub-15 s promise indefinitely. The
      child is killed so it cannot outlive the gate;
    - **pytest exited non-zero, except 5.** A partially-failed collection prints
      `"5 tests collected, 2 errors"` and exits 2, so a parseable count is NOT
      proof the collection succeeded — trusting it routed a broken collection
      onto the serial fast path.

    Exit **5** is the deliberate exception: it is pytest's "no tests collected",
    i.e. a KNOWN zero, and returns `0`. Folding it into "unknown" made
    `_resolve_files_workers` boot xdist for a target with no tests at all —
    exactly the fixed overhead this whole change exists to remove.

    Uses `subprocess.Popen` directly (rather than `_run`) so the test
    suite can assert this subprocess gets utf-8/replace decoding AND does
    NOT inherit `COVERAGE_CORE` — coverage is inactive during collection,
    and the count must never pay the sysmon tracer's cost.
    """
    count_cmd = [VENV_PYTHON, "-m", "pytest", "--collect-only", "-q", *targets, *extra]
    count_proc = subprocess.Popen(
        count_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        cwd=str(REPO_ROOT),
    )
    try:
        count_stdout, _ = count_proc.communicate(timeout=_COLLECT_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        # Reap it. `kill()` alone leaves the child unwaited with both pipes
        # open, so CPython emits `ResourceWarning: subprocess N is still
        # running` into the middle of the gate's own output.
        #
        # The reap is itself bounded: SIGKILL reaches only the direct child, so
        # a grandchild holding the inherited pipes (a conftest or plugin that
        # spawns a helper at import) would otherwise turn this into an
        # indefinite stall of the whole gate — strictly worse than the
        # ResourceWarning. A wedged reap is given up on; the warning is the
        # lesser evil.
        count_proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            count_proc.communicate(timeout=_COLLECT_REAP_TIMEOUT_SECONDS)
        return None
    if count_proc.returncode == _PYTEST_RC_NO_TESTS:
        return 0
    if count_proc.returncode != 0:
        return None
    for line in count_stdout.split("\n"):
        m = _COLLECTED_RE.match(line.strip())
        if m:
            selected, collected = m.groups()
            return int(selected if selected is not None else collected)
    return None


def _stream_pytest(
    cmd: list[str],
    total_tests: int | None = None,
    env: dict[str, str] | None = None,
) -> dict:
    """Run pytest with real-time progress reporting.

    Prints a progress line every ~10% of tests. Returns a result dict
    (`name`, `passed`, `returncode`, `coverage`, `missing`, `detail`,
    `stderr`, `failed_ids`: the short summary's lines of a failed run,
    `_failed_id_lines`). The main subprocess runs with `COVERAGE_CORE=sysmon`
    for faster coverage tracking.

    `total_tests` — ONE parameter, three modes:

    - `None` → collect the denominator here, against the whole `TESTS_DIR`
      tree but `tests/qs`. That is the product seed's (`seed_testmon`)
      semantics: it really does run every product test.
    - `_LEARN_FROM_STREAM` → unknown; read it off the run's own `[N/M]`
      progress suffix. `_run_impacted_pass` uses this because testmon's
      selection size is unknowable up front, and `check_pytest_files` uses it
      when its collect probe came back unknown.
    - any other `int` → the caller already knows the count; spawn NOTHING extra
      and treat it as authoritative. `check_pytest_files` passes the count it
      needed anyway for its worker decision. A genuine `0` is authoritative
      too — a stray `[N/M]` must not redefine it.

    Both subprocess invocations explicitly pass `encoding="utf-8"` and
    `errors="replace"` so decoding pytest output never crashes under
    `LANG=C` / `LC_ALL=POSIX`. The default `text=True` would fall
    back to the system locale and raise `UnicodeDecodeError` mid-stream
    on non-ASCII content (Unicode ellipses, curly quotes in parametrize
    ids, non-ASCII assertion messages).

    `env` is added to the pytest process's environment.
    """
    learn_from_stream = total_tests == _LEARN_FROM_STREAM
    if learn_from_stream:
        total_tests = 0
    elif total_tests is None:
        total_tests = _collect_test_count([str(TESTS_DIR)], _HARNESS_IGNORE) or 0

    milestone_every = max(1, total_tests // 10) if total_tests > 0 else 50

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        cwd=str(REPO_ROOT),
        env={**_pytest_env(), **(env or {})},
    )

    stdout_lines: list[str] = []
    stderr_lines: list[str] = []
    live_passed = 0
    live_failed = 0
    live_errors = 0
    last_milestone = 0

    def _read_stderr() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            stderr_lines.append(line)

    stderr_thread = threading.Thread(target=_read_stderr, daemon=True)
    stderr_thread.start()

    assert proc.stdout is not None
    for line in proc.stdout:
        stdout_lines.append(line)

        cleaned = _clean_pytest_line(line)
        is_progress_line = bool(cleaned) and all(c in _PROGRESS_CHARS for c in cleaned)

        # Learn the denominator from the run's own output. Under
        # `-o console_output_style=count` every progress line carries a
        # `[current/total]` suffix whose total is the SELECTED count, which a
        # testmon pass cannot know up front. Only fill a denominator the
        # caller declared UNKNOWN: a caller-supplied count already paid for a
        # real collection and stays authoritative — including a genuine 0.
        #
        # `is_progress_line` is required, not just the `[N/M]` shape: collection
        # errors print BEFORE any progress line, so a traceback or source line
        # ending in that shape (`RATIO = SCALE[1/2]`, an echoed parametrize id)
        # would otherwise latch a bogus denominator for the whole run and make
        # the progress line read `100% (2/2)` for a 40-test run.
        if learn_from_stream and total_tests == 0 and is_progress_line:
            seen = _COUNT_SUFFIX_RE.search(_XDIST_PREFIX_RE.sub("", line).rstrip())
            if seen:
                total_tests = int(seen.group(1))
                milestone_every = max(1, total_tests // 10)

        # Mid-run progress: count chars on dotted-progress lines.
        if is_progress_line:
            live_passed += cleaned.count(".")
            live_failed += cleaned.count("F")
            live_errors += cleaned.count("E")
            current = live_passed + live_failed + live_errors
            if total_tests > 0 and current >= last_milestone + milestone_every:
                pct = min(100, int(current / total_tests * 100))
                sys.stderr.write(
                    f"  pytest: {pct}% ({current}/{total_tests})"
                    f" | passed={live_passed} failed={live_failed} errors={live_errors}\n"
                )
                sys.stderr.flush()
                last_milestone = current

    proc.wait()
    stderr_thread.join(timeout=5)

    stdout_text = "".join(stdout_lines)
    stderr_text = "".join(stderr_lines)

    # Final count line uses the authoritative parser (summary line wins).
    # skipped/xfailed/xpassed count in the total, so suites with xfail markers
    # don't appear short; zero-count labels are left out. The line is printed
    # on a 0-test run too: that is the most common inner-loop run (a `.py`
    # edit testmon deselects to 0 tests), and `done (0/0)` is what says the
    # pass ran.
    counts = _parse_pytest_output(stdout_text)
    final_total = sum(counts[k] for k in _COUNT_KEYS)
    denom = total_tests if total_tests > 0 else final_total
    parts = [
        f"passed={counts['passed']}",
        f"failed={counts['failed']}",
        f"errors={counts['errors']}",
    ]
    for optional_key in ("skipped", "xfailed", "xpassed"):
        if counts[optional_key]:
            parts.append(f"{optional_key}={counts[optional_key]}")
    sys.stderr.write(f"  pytest: done ({final_total}/{denom}) | {' '.join(parts)}\n")
    sys.stderr.flush()

    passed = proc.returncode == 0
    coverage = None
    missing_lines = []
    for line in stdout_text.split("\n"):
        if "TOTAL" in line and "%" in line:
            parts = line.split()
            for p in parts:
                if p.endswith("%"):
                    coverage = p
        if "FAIL" in line and "%" in line:
            missing_lines.append(line.strip())
    return {
        "name": "pytest",
        "passed": passed,
        # The raw pytest exit code: `seed_testmon` tells a mere test failure
        # (1, the baseline is still written) from a collection error or a
        # crash (2 and above, the baseline may be partial).
        "returncode": proc.returncode,
        "coverage": coverage,
        "missing": missing_lines[:10],
        "detail": stdout_text[-500:] if not passed else "",
        "stderr": stderr_text[-300:] if not passed else "",
        "failed_ids": _failed_id_lines(stdout_lines) if not passed else [],
    }


def _failed_id_lines(stdout_lines: list[str]) -> list[str]:
    """The `FAILED ` and `ERROR ` lines of pytest's short test summary, whole and in order (QS-569).

    Only the lines after the separator holding `short test summary info`
    (`-ra` in `pytest.ini` makes pytest write it): a captured log record
    before it (`ERROR    module:file.py:12 …`) is not a failing test.
    """
    ids: list[str] = []
    in_summary = False
    for raw in stdout_lines:
        line = raw.rstrip("\n")
        if not in_summary:
            in_summary = line.startswith("=") and "short test summary info" in line
        elif line.startswith(("FAILED ", "ERROR ")):
            ids.append(line)
    return ids


# QS-547: the harness's tests, `tests/qs`, run in their own pytest invocation,
# which never loads the product conftest (`tests/conftest.py`): pytest loads a
# conftest only from `--confcutdir` down. Every product invocation ignores them.
_HARNESS_TESTS = "tests/qs"
_HARNESS_IGNORE = f"--ignore={_HARNESS_TESTS}"
_HARNESS_CONFCUTDIR = f"--confcutdir={_HARNESS_TESTS}"
# QS-569 D7: the failing ids are printed above the hint; it names no command for the whole directory.
_HARNESS_HINT = (
    "the harness tests run without the product conftest; rerun the failing ones: "
    "python scripts/qs/quality_gate.py --quick <their node ids>; "
    f"debug one: pytest <node id> {_HARNESS_CONFCUTDIR}"
)


def _split_test_paths(paths: list[str]) -> tuple[list[str], list[str]]:
    """Route test paths to the product invocation and to the harness one: `(product, harness)`.

    A path under `tests/qs` (a node id by its file, an absolute path alike)
    is the harness's. `tests`, `tests/` and `.` cover both: the product side
    keeps the path (its invocation ignores `tests/qs`) and the harness side
    gets `tests/qs`. Every other path is the product's. Each side keeps its
    order, without repeats.
    """
    product: list[str] = []
    harness: list[str] = []

    def add(side: list[str], path: str) -> None:
        if path not in side:
            side.append(path)

    for raw in paths:
        file_part, sep, node = raw.partition("::")
        side, canonical = _test_path_side(Path(os.path.normpath(REPO_ROOT / file_part)))
        # A spelling matched on disk is passed as its canonical path: pytest matches
        # `--confcutdir` and `--ignore` by spelling (review F-006).
        spelled = raw if canonical is None else f"{canonical}{sep}{node}"
        if side == "harness":
            add(harness, spelled)
        elif side == "both":
            add(product, spelled)
            covered = canonical is not None or Path(file_part).is_absolute()
            add(harness, str(REPO_ROOT / _HARNESS_TESTS) if covered else _HARNESS_TESTS)
        else:
            add(product, raw)
    return product, harness


def _same_file(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _test_path_side(absolute: Path) -> tuple[str, Path | None]:
    """`harness`, `both` (it covers `tests/qs` and more) or `product`, for a normalised absolute test path.

    By its spelling under `REPO_ROOT` first; else by what it is on disk, so
    that a spelling `--quick` accepts (it resolves the path: a symlinked
    prefix, another letter case on a case-insensitive volume) is routed as
    the file it names (review F-006). The second item is the canonical path
    under `REPO_ROOT` when the side came from the disk, else None.
    """
    try:
        rel = absolute.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel = None
    if rel is not None:
        if rel == _HARNESS_TESTS or rel.startswith(_HARNESS_TESTS + "/"):
            return "harness", None
        if rel in (".", "tests"):
            return "both", None
    for directory in (REPO_ROOT, TESTS_DIR):
        if _same_file(absolute, directory):
            return "both", directory
    harness_dir = REPO_ROOT / _HARNESS_TESTS
    for candidate in (absolute, *absolute.parents):
        if _same_file(candidate, harness_dir):
            return "harness", harness_dir / absolute.relative_to(candidate)
    return "product", None


def _harness_cmd(paths: list[str], *extra: str) -> list[str]:
    """The pytest command of a harness run on `paths`: its own invocation, no product conftest."""
    if not paths:
        raise ValueError("a harness run needs a path: no path given")
    return [VENV_PYTHON, "-m", "pytest", *paths, _HARNESS_CONFCUTDIR, *extra]


def _run_test_side(paths: list[str], *, harness: bool) -> dict:
    """One invocation of `check_pytest_files`: the product's or the harness's."""
    abs_files = [str(REPO_ROOT / f) for f in paths]
    flags = (_HARNESS_CONFCUTDIR,) if harness else (_HARNESS_IGNORE,)
    # Narrow the collect-only probe to the cited paths so we don't walk the
    # whole `tests/` tree just to count one file's tests (review-fix #01
    # finding 2). It takes the invocation's own flags.
    count = _collect_test_count(abs_files, *flags)
    workers = _resolve_files_workers(count)
    # `-o console_output_style=count` matches the impacted pass. It is what makes
    # the unknown-count path (`_LEARN_FROM_STREAM` below) able to learn a
    # denominator at all: under the default style pytest prints `[NN%]`, the
    # `[N/M]` shape never appears, and mid-run progress silently vanishes.
    style = ["-q", "-o", "console_output_style=count"]
    if harness:
        cmd = _harness_cmd(abs_files, *style)
    else:
        cmd = [VENV_PYTHON, "-m", "pytest", *abs_files, _HARNESS_IGNORE, *style]
    if workers is not None:
        cmd.extend(["-n", workers])
    # An unknown count (`None`) must NOT be forwarded: `_stream_pytest` would
    # read it as "collect the whole tree yourself" and spawn a second probe. It
    # maps to the explicit learn-from-the-stream sentinel rather than to `0`,
    # which is a real (authoritative) count.
    return _stream_pytest(cmd, total_tests=count if count is not None else _LEARN_FROM_STREAM)


def check_pytest_files(test_files: list[str]) -> dict:
    """Run pytest on specific test paths (files, directories or node ids), no coverage.

    Serves `--quick` and the extra tests of `--impacted`.

    The paths are split by `_split_test_paths`: the product's run in one
    invocation, which ignores `tests/qs`, the harness's in another, built by
    `_harness_cmd` (QS-547). An empty side starts nothing. The verdict is one
    result: it passes when both sides pass, and a failing side's output and
    its `failed_ids` are labelled with its side.

    Serial fast path: xdist's spin-up (one whole-target collection per
    worker, each re-importing the HA-heavy conftest) costs several seconds
    regardless of how few tests run. Measured on a 43-test target: serial
    11.5 s vs xdist 16.8 s (pytest phase). So a target at or below
    `_SERIAL_MAX_TESTS` runs single-process, and says so. One
    `--collect-only` probe per side (`_collect_test_count`) serves BOTH that
    decision and the progress denominator. A missing xdist falls back to
    serial silently.
    """
    if not test_files:
        return {"name": "pytest (no test files changed)", "passed": True, "detail": ""}

    product, harness = _split_test_paths(test_files)
    sides = [("product", product, False), ("harness", harness, True)]
    results = [(name, _run_test_side(paths, harness=is_harness)) for name, paths, is_harness in sides if paths]
    if len(results) == 1 and results[0][0] == "product":
        return results[0][1]
    failing = [(name, result) for name, result in results if not result["passed"]]
    # One line per failing side first, the harness's with its hint:
    # `--quick` prints only the first lines of `detail` (review F-008).
    detail = [f"[{name}] FAIL" + (f" — {_HARNESS_HINT}" if name == "harness" else "") for name, _ in failing]
    stderr: list[str] = []
    failed_ids: list[str] = []
    for name, result in failing:
        if result.get("detail"):
            detail.append(f"[{name}] {result['detail']}")
        if result.get("stderr"):
            stderr.append(f"[{name}] {result['stderr']}")
        failed_ids.extend(f"[{name}] {line}" for line in result.get("failed_ids", []))
    return {
        "name": "pytest",
        "passed": not failing,
        "returncode": next((result.get("returncode", 1) for _, result in failing), 0),
        "coverage": None,
        "missing": [],
        "detail": "\n".join(detail),
        "stderr": "\n".join(stderr),
        "failed_ids": failed_ids,
    }


def _captured_check(name: str, cmd: list[str]) -> dict:
    """Run one lint/type command with its output captured, for `--impacted`.

    A broken config or a missing tool reports on stderr only, so both
    streams are kept.
    """
    _emit(name, "running")
    result = _run(cmd)
    passed = result.returncode == 0
    _emit(name, "PASS" if passed else "FAIL")
    return {
        "name": name,
        "passed": passed,
        "detail": result.stdout.strip()[-500:] if not passed else "",
        "stderr": result.stderr.strip()[-500:] if not passed else "",
    }


def check_ruff_lint() -> dict:
    """Run ruff check."""
    return _captured_check("ruff_lint", _ruff_cmd("check"))


def check_ruff_format() -> dict:
    """Run ruff format check."""
    return _captured_check("ruff_format", _ruff_cmd("format", "--check"))


def check_mypy() -> dict:
    """Run mypy."""
    return _captured_check("mypy", _mypy_cmd())


def check_translations() -> dict:
    """Regenerate `translations/en.json` and fail when that changes it.

    The one translations check, for `--impacted`, the full run and CI's
    aggregate job. A missing source file or a generator failure fails too: a
    deleted `en.json` reads as empty before the run, so a regenerated one
    differs.
    """
    _emit("translations", "checking")
    if not STRINGS_JSON.exists():
        _emit("translations", "FAIL (no strings.json)")
        return {
            "name": "translations",
            "passed": False,
            "detail": "custom_components/quiet_solar/strings.json is missing",
        }

    gen_script = REPO_ROOT / "scripts" / "generate-translations.sh"
    if not gen_script.exists():
        _emit("translations", "FAIL (no generate script)")
        return {
            "name": "translations",
            "passed": False,
            "detail": "scripts/generate-translations.sh is missing",
        }

    # Capture current en.json content
    en_before = TRANSLATIONS_EN.read_text() if TRANSLATIONS_EN.exists() else ""

    # A generator failure exits non-zero before writing, leaving en.json
    # unchanged, so the exit code is checked first. Invalid JSON, a missing HA
    # strings file or no `python3` on PATH all land here: the headline reports
    # the exit code rather than guessing the cause.
    gen = _run(["bash", str(gen_script)])
    if gen.returncode != 0:
        _emit("translations", "FAIL (generator failed)")
        return {
            "name": "translations",
            "passed": False,
            "detail": f"scripts/generate-translations.sh exited {gen.returncode} — "
            "see stderr below (e.g. invalid JSON or an unresolvable "
            "[%key:...%] reference in strings.json)",
            "stderr": gen.stderr.strip()[-500:],
        }

    # Check if our translations file changed (the only thing that matters)
    en_after = TRANSLATIONS_EN.read_text() if TRANSLATIONS_EN.exists() else ""
    if en_before != en_after:
        _emit("translations", "FAIL (outdated)")
        return {
            "name": "translations",
            "passed": False,
            "detail": "translations/en.json was outdated and has been regenerated. Stage the updated file.",
        }

    _emit("translations", "PASS")
    return {"name": "translations", "passed": True, "detail": ""}


# The order `--impacted` reports its cheap gates in.
_CHEAP_GATE_ORDER = ("ruff_format", "ruff_lint", "mypy", "translations")

# The one-line reproduce / fix command `--impacted` prints under a failing
# cheap gate. `translations` has none: its `detail` already says what to do.
_CHEAP_GATE_HINTS: dict[str, str] = {
    "ruff_format": f"fix: venv/bin/ruff format {' '.join(LINT_TARGETS)}",
    "ruff_lint": f"rerun: venv/bin/ruff check {' '.join(LINT_TARGETS)} (add --fix to auto-fix)",
    "mypy": f"rerun: venv/bin/python -m mypy {' '.join(LINT_TARGETS)}",
}


def _run_cheap_gates_parallel(
    specs: list[tuple[Callable[..., Any], dict[str, Any], list[str]]],
) -> list[dict]:
    """Run cheap gates concurrently and return their results (unordered).

    Each spec is `(callable, kwargs, gate_names)`. The callable returns one
    result dict. `gate_names` lists the gate names this callable is
    responsible for — used to synthesize failure results when the callable
    raises, so an unhandled exception in one gate doesn't abort the others
    and let the traceback escape `main()`.
    """
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=len(specs)) as pool:
        futures = {pool.submit(fn, **kwargs): names for fn, kwargs, names in specs}
        for f in as_completed(futures):
            names = futures[f]
            try:
                result = f.result()
            except Exception as exc:  # noqa: BLE001 — synthesize a failure
                # Synthesize one failure dict per gate name this future owned.
                for name in names:
                    results.append(
                        {
                            "name": name,
                            "passed": False,
                            "detail": "",
                            "stderr": f"<exception>: {exc}",
                        }
                    )
                continue
            results.append(result)
    return results


def _output_results(results: list[dict], *, all_passed: bool) -> None:
    """Print the gate results."""
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"  [{status}] {r['name']}")
        # Detail and stderr, each its first 5 lines, detail first: a generator
        # failure's detail says "see stderr below", and ruff/mypy can populate
        # both. Then every failing test of a pytest run, whole (QS-569).
        if not r["passed"]:
            for field in ("detail", "stderr"):
                reason = r.get(field)
                if reason:
                    for line in reason.split("\n")[:5]:
                        print(f"         {line}")
            for line in r.get("failed_ids", []):
                print(f"         {line}")
    print()
    if all_passed:
        print("All quality gates passed.")
    else:
        failed = [r["name"] for r in results if not r["passed"]]
        print(f"FAILED gates: {', '.join(failed)}")


# --- QS-276: impacted-tests inner loop (`--impacted`) + testmon seeding ---
#
# `--impacted` runs only the testmon-selected tests under
# `--cov=custom_components/quiet_solar`, writes `coverage.xml`, and lets
# `diff-cover` assert the CHANGED lines are 100% covered. The whole-repo
# 100% gate stays authoritative in CI; this is the sub-~15s inner loop.

# NH1 (review-fix #04): `--impacted` writes a single fixed coverage.xml at
# the repo root and immediately consumes it with diff-cover. This assumes
# ONE `--impacted` run per worktree at a time — two overlapping runs in the
# same worktree would race on this path (run A's diff-cover could read run
# B's freshly-overwritten XML). The implement agents never run `--impacted`
# concurrently in one worktree (each task has its own worktree), so this
# documented single-run constraint is the accepted resolution rather than a
# per-run temp path.
COVERAGE_XML = REPO_ROOT / "coverage.xml"
TESTMON_DATA = REPO_ROOT / ".testmondata"
# Where `--seed-testmon` builds the next baseline before it replaces
# `TESTMON_DATA`. testmon is pointed at it by name, not by absolute path: see
# `seed_testmon`.
SEED_SIDE = REPO_ROOT / ".testmondata.next"
# The seed's marker: who is seeding this checkout, and how the last seed
# ended. Beside the baseline, whatever the seeding process's cwd.
SEED_STATUS = REPO_ROOT / ".testmondata.seed-status"
# The values of the marker's `state` field.
_SEED_STATE_RUNNING = "running"
_SEED_STATE_OK = "ok"
_SEED_STATE_INCOMPLETE = "incomplete"
_SEED_STATE_SKIPPED = "skipped"
# QS-278: the persistent coverage DATA file (coverage.py's default). The
# `--impacted` gate runs testmon-selected tests with `--cov-append` so
# coverage ACCUMULATES across inner-loop invocations. testmon 2.2.0
# correctly selects 0 tests for a no-op re-run (and only a small subset for
# a single-file edit); without accumulation, pytest-cov would erase
# `.coverage` and emit a report covering only THIS run, so any line changed
# vs origin/<base> but not re-exercised this run would read as uncovered and
# diff-cover would FAIL spuriously. Accumulation keeps prior coverage so the
# changed-line verdict stays correct while the run stays fast. The data is
# reset only on a fresh select-all baseline (see `_reset_coverage_data`).
COVERAGE_DATA = REPO_ROOT / ".coverage"

# QS-276 review-fix S1: cap the inner-loop `git fetch origin <base>` so a
# dead/slow remote degrades to a stale base + warning instead of hanging
# the gate. CI re-fetches authoritatively, so a short bound is safe.
_FETCH_TIMEOUT_SECONDS = 15.0

# QS-290 (S-7): skip the `--impacted` `git fetch origin <base>` when the
# per-worktree `FETCH_HEAD` marker shows `origin/<base>` was fetched more
# recently than this. Repeat inner-loop runs within a TDD burst re-fetch the
# same ref for nothing.
#
# Safe by construction: a stale base is OLDER, so diff-cover's changed-line
# set is a SUPERSET — a TTL hit can turn a PASS into a FAIL, never a FAIL into
# a PASS. (Not turned into a test: that is a property of git's merge-base
# semantics, so any such test would assert the mock.) After a force-push of
# the base the stale ref may not be an ancestor at all, but the window is 10
# minutes and the existing code already tolerates a stale base when a fetch
# fails — so this is not a new class of risk.
_FETCH_TTL_SECONDS = 600.0

# QS-276 review-fix NH1: bound the diff-cover subprocess too — a
# pathological hang there would break the same sub-15s inner-loop promise
# as an unbounded fetch (S1). diff-cover only parses an already-written
# coverage.xml + a git diff, so a generous cap is safe.
_DIFF_COVER_TIMEOUT_SECONDS = 60.0


def _impacted_tooling_available() -> bool:
    """Return True iff `testmon` AND `diff_cover` import from VENV_PYTHON.

    Probes the venv interpreter (same reasoning as `_has_xdist`) so the
    check reflects the environment pytest / diff-cover actually run in,
    not the orchestrator's.
    """
    probe = (
        "import importlib.util as u, sys; sys.exit(0 if u.find_spec('testmon') and u.find_spec('diff_cover') else 1)"
    )
    return _run([VENV_PYTHON, "-c", probe]).returncode == 0


def _testmon_available() -> bool:
    """Return True iff `testmon` imports from VENV_PYTHON.

    Narrower probe than `_impacted_tooling_available` (QS-276 review-fix
    S2): `--seed-testmon` only runs `pytest --testmon` — it never invokes
    diff-cover — so the post-merge baseline refresh must not be blocked
    when diff-cover happens to be absent.
    """
    probe = "import importlib.util as u, sys; sys.exit(0 if u.find_spec('testmon') else 1)"
    return _run([VENV_PYTHON, "-c", probe]).returncode == 0


# QS-276 review-fix N3/NH4: accept the common truthy spellings CI systems
# use — `1`, `true`, `yes`, `on`, plus the single-letter `y` / `t` some
# providers emit — and also honor GitHub Actions' own provider var, which
# it always sets to `true`.
_CI_TRUTHY = ("1", "true", "yes", "on", "y", "t")


def _is_ci() -> bool:
    """Return True when running under CI.

    Recognizes a truthy `CI` env var (accepted values:
    `1`/`true`/`yes`/`on`/`y`/`t`, case-insensitive; GitHub Actions sets
    `CI=true`) and falls back to GitHub Actions' own `GITHUB_ACTIONS=true`
    provider variable.
    """
    if os.environ.get("CI", "").strip().lower() in _CI_TRUTHY:
        return True
    return os.environ.get("GITHUB_ACTIONS", "").strip().lower() in _CI_TRUTHY


# QS-290 S-7: `FETCH_HEAD`'s last field for a fetched branch is
# `branch '<name>' of <remote-url>`, tab-separated after the sha and an optional
# `not-for-merge` flag. Verified against real git for `git fetch origin <base>`,
# `git fetch origin <other>`, `git fetch upstream <base>`, and a bare
# `git fetch origin` (which lists the base plus `not-for-merge` siblings). Kept in
# sync with the branch `_fetch_base` actually fetches: the gate's base (QS-540).
def _fetch_head_field(base: str) -> str:
    return f"branch '{base}' of "


# QS-540 D15: the gate's base branch, resolved once per run (`_gate_base`), and the
# labels of the task's issue, read at most once per process and shared by the base
# and the lane check (`_fetch_lane_labels`).
_GATE_BASE: str | None = None
_LANE_LABELS: dict[tuple[int, str], list[str] | None] = {}


def _gate_base() -> str:
    """The branch the gate diffs against, resolved once per process (`_resolve_gate_base`)."""
    global _GATE_BASE  # noqa: PLW0603 - one base per run
    if _GATE_BASE is None:
        _GATE_BASE = _resolve_gate_base()
    return _GATE_BASE


def _resolve_gate_base() -> str:
    """QS-540 D15: `$GITHUB_BASE_REF` when set and not empty (CI on a PR); else the
    `base:` label of the issue of a task branch; else the project's setting
    `base_branch` — on a non-task branch, with no `base:` label, or, with a warning,
    when the task's names or labels cannot be read or hold two or an invalid `base:`
    label; else, with a warning, when the setting cannot be read, the default base.

    The siblings are imported here, not at load time: a gate copied without its
    siblings must still load (tests/test_quality_gate.py).
    """
    ci_base = os.environ.get("GITHUB_BASE_REF", "").strip()
    if ci_base:
        return ci_base
    import project_settings  # type: ignore[import-not-found]  # noqa: PLC0415
    import task_base  # type: ignore[import-not-found]  # noqa: PLC0415
    import task_names  # type: ignore[import-not-found]  # noqa: PLC0415

    labelled, problem = None, None
    main = project_settings.main_checkout_of(REPO_ROOT)
    try:
        names = task_names.names(REPO_ROOT)
        resolved = _resolve_lane_issue()
    except project_settings.SettingsError as exc:
        names, resolved, problem = None, None, f"the task's names cannot be read ({exc})"
    if names is not None and resolved is not None:
        issue, branch = resolved
        labels = _fetch_lane_labels(issue, branch)
        if labels is None:
            problem = f"the labels of issue #{issue} could not be read"
        else:
            try:
                labelled = task_base.from_labels(labels, names)
            except task_base.TaskBaseError as exc:
                problem = f"the labels of issue #{issue} give no base ({exc})"
    if labelled is not None:
        return labelled
    try:
        # Names that cannot be read leave the task-branch check out: the same file gives the setting.
        base = project_settings.base_branch(main) if names is None else task_base.setting(main, names)
    except project_settings.SettingsError as exc:
        base = project_settings.DEFAULT_BASE_BRANCH
        problem = f"the project's setting base_branch cannot be read ({exc})"
    if problem is not None:
        _emit("base", f"warning: {problem} — diffing against origin/{base}")
    return base


def _normalize_remote_url(url: str) -> str:
    """Canonicalize a remote URL for comparison against `FETCH_HEAD`'s spelling.

    git STRIPS a trailing `.git` when writing `FETCH_HEAD` but
    `git remote get-url origin` keeps it — verified on this repo
    (`https://github.com/tmenguy/quiet-solar.git` vs
    `…/quiet-solar`) and in a local clone with an explicit `.git` path. Comparing
    raw strings would therefore never match, silently disabling the TTL
    everywhere.
    """
    trimmed = url.strip().rstrip("/")
    return trimmed[: -len(".git")] if trimmed.endswith(".git") else trimmed


def _fetch_head_records_origin_base(marker: Path) -> bool:
    """True iff `FETCH_HEAD` records a fetch that brought **origin's** base branch down (QS-540: the gate's base).

    `FETCH_HEAD` records the last fetch of *anything*. `gh pr checkout <n>`
    (fetches `refs/pull/N/head`), `git fetch origin <other-branch>`, an editor
    plugin fetching tags — each rewrites the marker without advancing
    `origin/<base>`. A fresh mtime alone therefore cannot support the claim the
    skip line makes, and the "staleness is bounded at 10 minutes" argument
    justifying the whole TTL would not hold.

    The REMOTE matters too, not just the branch name: matching only the
    `branch '<base>' of ` prefix accepted any remote's base. Verified in a
    two-remote clone — after `git fetch upstream <base>` the marker reads
    `branch '<base>' of …/upstream` while `origin/<base>`, the ref the base ladder
    actually resolves, was never fetched and may be arbitrarily stale. That is
    the standard fork workflow (`origin` = fork, `upstream` = canonical). The URL
    is already in the field being parsed, so checking it costs one cheap
    `git remote get-url`.

    The base flagged `not-for-merge` still counts — the ref came down, which is all
    the TTL needs. Any probe failure, unreadable marker, or absent `origin`
    returns False, i.e. "fetch as usual".

    (Keying the TTL on the mtime of the base's remote-tracking ref instead was rejected on
    measurement: after a clone that ref is PACKED, so the loose path does not
    exist at all, and even when loose git does not rewrite it when a fetch finds
    no new commits. A quiet base is the common case, so that marker would make
    the TTL never hit and delete the feature's entire benefit.)
    """
    remote = _run(["git", "remote", "get-url", "origin"])
    if remote.returncode != 0:
        return False
    origin_url = _normalize_remote_url(remote.stdout)
    if not origin_url:
        return False
    wanted = _fetch_head_field(_gate_base())
    try:
        content = marker.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    for line in content.splitlines():
        field = line.split("\t")[-1].strip()
        if not field.startswith(wanted):
            continue
        if _normalize_remote_url(field[len(wanted) :]) == origin_url:
            return True
    return False


def _fetch_head_age() -> float | None:
    """Age in seconds since `origin/<base>` was last fetched, or None if unknown.

    QS-290 (S-7). The marker path is resolved via
    `git rev-parse --git-path FETCH_HEAD` rather than hardcoded: in a LINKED
    worktree it lives at `<main>/.git/worktrees/<name>/FETCH_HEAD` and `.git`
    itself is a *file*, so a literal `.git/FETCH_HEAD` would be a path under a
    non-directory and the TTL would silently never hit.

    None (= "unknown, do not skip") on every uncertainty, so an unknown always
    degrades to fetching exactly as before the TTL existed:

    - any `rev-parse` failure or empty output;
    - an absent / unreadable marker;
    - **a 0-byte marker**. A FAILED fetch still
      bumps the mtime but truncates the file — verified against real git with
      the remote removed: rc=128, mtime advanced, size 0. Reading that as
      freshness meant the first offline run warned "diff base may be stale vs
      CI" and then every run for the next 10 minutes silently skipped, never
      retrying even seconds after connectivity returned. The TTL would have
      switched OFF the very warning QS-276 S1 added to keep a failed fetch
      observable;
    - a marker that records a fetch of something other than **origin's** base
      (see `_fetch_head_records_origin_base`);
    - **a future mtime**. The previous
      `max(0.0, …)` clamped an impossible timestamp to age 0.0, skipping the
      fetch for the entire duration of the skew rather than for 10 minutes —
      reproducible via an NTP step correction, VM suspend/resume, dual boot, or
      a network share whose server clock runs ahead.
    """
    probe = _run(["git", "rev-parse", "--git-path", "FETCH_HEAD"])
    if probe.returncode != 0:
        return None
    raw = probe.stdout.strip()
    if not raw:
        return None
    marker = REPO_ROOT / raw
    try:
        stat = marker.stat()
    except OSError:
        # Absent marker (never fetched in this worktree) or an unreadable path.
        return None
    if stat.st_size == 0:
        return None
    if not _fetch_head_records_origin_base(marker):
        return None
    age = time.time() - stat.st_mtime
    if age < 0:
        return None
    return age


def _fmt_fetch_age(age: float) -> str:
    """Render the since-last-fetch age compactly for the skip line: `12s` / `3m`."""
    return f"{int(age)}s" if age < 60 else f"{int(age // 60)}m"


def _fetch_base() -> None:
    """Best-effort `git fetch origin <base>` (the gate's base), warning on failure.

    Ignore failure — an offline dev still resolves a local base or the
    upstream merge-base. QS-276 review-fix S1: bound the fetch so a hung/slow
    remote can't block the sub-15s inner loop, and WARN on a non-zero result so
    a silently-failed fetch (offline / timeout) — which leaves a stale
    `origin/<base>` whose changed-line set may diverge from CI's — is observable
    instead of pretending the base was fetched fresh.
    """
    base = _gate_base()
    fetch = _run(["git", "fetch", "origin", base], timeout=_FETCH_TIMEOUT_SECONDS)
    if fetch.returncode != 0:
        _emit(
            "impacted",
            f"warning: `git fetch origin {base}` failed/timed out — diff base may be stale vs CI",
        )


def _resolve_diff_base() -> str | None:
    """Resolve the `--impacted` diff base: fetch `origin/<base>`, then walk the ladder.

    `origin/<base>` is fetched first so the local changed-line set matches
    CI's. Returns the resolved ref / sha, or None when nothing resolves
    (offline / fresh worktree with no upstream); the caller then warns and
    skips the diff-coverage check. The base is live git, independent of the
    seeded `.testmondata`.

    The fetch is TTL-cached on when `origin/<base>` was last fetched. If the
    base then fails to resolve, the fetch is retried ONCE — a skipped fetch
    must never be the reason we give up.
    """
    age = _fetch_head_age()
    if age is not None and age < _FETCH_TTL_SECONDS:
        skipped_fetch = True
        _emit("impacted", f"diff base: fetch skipped (origin/{_gate_base()} fetched {_fmt_fetch_age(age)} ago)")
    else:
        skipped_fetch = False
        _fetch_base()
    base = _resolve_base_ladder()
    if base is None and skipped_fetch:
        _fetch_base()
        # The first walk already emitted any shallow-clone warning;
        # repeating it for the same invocation is noise.
        base = _resolve_base_ladder(warn=False)
    if base is not None:
        # Name the chosen base so an unexpected diff-cover range is debuggable.
        _emit("impacted", f"diff base: {base}")
    return base


def _resolve_base_ladder(warn: bool = True) -> str | None:
    """Walk `origin/<base>` → `<base>` → upstream merge-base, `<base>` the gate's base (QS-540); no fetching.

    The one base ladder: the diff-coverage base (`_resolve_diff_base`) and
    the change set (`_change_set`) both come from it.

    A candidate ref is only accepted if it shares a merge-base with HEAD: a
    shallow clone can resolve `origin/<base>` to a commit with no common
    ancestor, which would diff against unrelated history. `warn=False`
    silences the warning about such a ref.
    """
    base = _gate_base()
    for ref in (f"origin/{base}", base):
        if _run(["git", "rev-parse", "--verify", ref]).returncode != 0:
            continue
        if _run(["git", "merge-base", ref, "HEAD"]).returncode == 0:
            return ref
        if warn:
            _emit("impacted", f"warning: {ref} has no merge-base with HEAD (shallow clone?) — skipping")
    upstream = _run(["git", "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"])
    tracked = upstream.stdout.strip()
    if upstream.returncode == 0 and tracked:
        mb = _run(["git", "merge-base", "HEAD", tracked])
        sha = mb.stdout.strip()
        if mb.returncode == 0 and sha:
            return sha
    return None


def _change_set(*, untracked: bool) -> list[str] | None:
    """Every path this branch changes against its merge-base with the gate's base, or None when git cannot say.

    The one change-set function. `--impacted` asks with `untracked=True`:
    diff-cover scores untracked files (`--include-untracked`), so they
    belong to what the pre-commit gate judges. The lane check and CI's
    doc-drift job ask with `untracked=False`: a local scratch file must not
    earn a verdict CI, which sees tracked files only, would not give.

    **A union of listings, all scoped to the merge-base.** No single git
    diff covers the committed range plus the working state:

    1. `git diff <merge-base>` — merge-base tree vs the WORKING tree: the
       unstaged edits.
    2. `git diff <merge-base> HEAD` — the committed range, exactly
       diff-cover's `base...HEAD`. Without it a `.py` changed in a branch
       commit but restored in the worktree vanishes from the set while
       diff-cover still scores that commit's added lines.
    3. `git diff --cached <merge-base>` — merge-base tree vs the INDEX.
       Without it a `.py` staged but restored in the worktree appears in no
       rung, yet it is what the `git commit` after this gate lands.
    4. `git ls-files --others --exclude-standard` — untracked files, on
       request.

    Scoping every rung to the merge-base (rather than to the base's tip) keeps
    the base's own commits since the fork out of the set.

    The merge-base is computed before `_resolve_diff_base`'s fetch, so it
    can differ from the one diff-cover uses later. An advance of
    `origin/<base>` only shrinks the post-fetch changed set; a force-push of
    the base can grow it, which is rare and bounded.

    **NUL-delimited, never line-delimited.** `core.quotePath` C-quotes
    non-ASCII paths and wraps them in double quotes, so such a path would
    not end in `.py` and would be classified wrong. `-z` emits the raw path;
    fields are not stripped, which would corrupt a path with leading or
    trailing spaces.

    **`--no-renames`.** With rename detection a `git mv` out of the package
    lists only the destination; without it both sides are listed, so a moved
    product file still counts as a product change.

    **Fail-closed.** Any non-zero git exit, or no resolvable base, yields
    None, never a shorter list: every caller reads None as "unknown" and a
    silently dropped listing would turn a git failure into a pass.
    """
    base = _resolve_base_ladder(warn=False)
    if base is None:
        return None
    mb = _run(["git", "merge-base", base, "HEAD"])
    merge_base = mb.stdout.strip()
    if mb.returncode != 0 or not merge_base:
        return None
    listings = [
        ["git", "diff", "--name-only", "-z", "--no-renames", merge_base],
        ["git", "diff", "--name-only", "-z", "--no-renames", merge_base, "HEAD"],
        ["git", "diff", "--name-only", "-z", "--no-renames", "--cached", merge_base],
    ]
    if untracked:
        listings.append(["git", "ls-files", "--others", "--exclude-standard", "-z"])
    paths: set[str] = set()
    for cmd in listings:
        listing = _run(cmd)
        if listing.returncode != 0:
            return None
        paths.update(field for field in listing.stdout.split("\0") if field)
    return sorted(paths)


# ---------------------------------------------------------------------------
# What `--impacted` runs beside the testmon pass: the CI-mirrored cheap
# checks, the doc-drift check and the tests testmon cannot select
# ---------------------------------------------------------------------------

# The repo-root dependency pins (and the primary root config) matched by exact
# path in rule (c). These are the repo-root copies: a same-named file elsewhere
# is not a dependency pin and does not belong here. `pyproject.toml` is ALSO
# covered by rule (d)'s basename set (as an override-config basename), and is
# kept here explicitly as the primary root config so rule (c) stays a complete
# statement of the root pins on its own.
_CHEAP_TOOL_CONFIG_PATHS = frozenset({"pyproject.toml", "requirements.txt", "requirements_test.txt"})

# Basenames that, if ADDED at the repo root or under a top-level directory of
# `LINT_TARGETS` (`_LINT_TOP_DIRS`), would OVERRIDE the root ruff config and so
# can flip the CI verdict (QS-371 S2). Mypy reads only the config of the
# directory it runs in, so its two names over-trigger: one cheap run, accepted.
# None exist today; the trigger fires the moment one is added.
_CHEAP_TOOL_CONFIG_BASENAMES = frozenset(
    {"pyproject.toml", "ruff.toml", ".ruff.toml", "mypy.ini", ".mypy.ini", "setup.cfg"}
)


def _path_moves_tool_verdict(p: str) -> bool:
    """True iff path `p` can change the ruff/mypy verdict on `LINT_TARGETS` (S2)."""
    # (a) any `.py` / `.pyi` the tools check (a stub overrides its module), or
    # a notebook, which ruff lints and formats by default.
    if p.endswith(_LINT_SUFFIXES) and _in_lint_targets(p):
        return True
    # (b) the `__init__` (or its stub) directly in a top-level directory: it
    # changes how mypy names the modules under it (import-path shape).
    if p in _LINT_TOP_INITS:
        return True
    # (c) the repo-root dependency / config files (exact paths).
    if p in _CHEAP_TOOL_CONFIG_PATHS:
        return True
    # (d) a config basename that would override the root config, added at the
    # repo root (no `/`) or anywhere under a top-level directory. Ruff picks
    # the closest config walking up from each file, so a config anywhere in
    # those trees (not just in a target) can flip CI's verdict.
    basename = p.rsplit("/", 1)[-1]
    if basename in _CHEAP_TOOL_CONFIG_BASENAMES and ("/" not in p or p.startswith(_LINT_TOP_DIRS)):
        return True
    # (e) a root `*.py`/`*.pyi`: mypy resolves the scripts' bare-name imports
    # (`import utils`) from the repo root, so one can shadow a script module.
    return "/" not in p and p.endswith((".py", ".pyi"))


# The translations generator's inputs (`generate_translations.py` reads only
# strings.json and the HA strings file) plus the generator itself.
_CHEAP_TRANSLATIONS_PATHS = frozenset(
    {
        "custom_components/quiet_solar/strings.json",
        "scripts/strings_from_homeassistant.json",
        "scripts/generate_translations.py",
        "scripts/generate-translations.sh",
    }
)
_CHEAP_TRANSLATIONS_PREFIX = "custom_components/quiet_solar/translations/"
# The top-level directories of `LINT_TARGETS` (`custom_components/`,
# `scripts/`, `tests/`), derived so the trigger follows the targets: an
# override config anywhere under one of them moves the verdict, because ruff
# walks up from each file to the closest config.
_LINT_TOP_DIRS = tuple(sorted({t.split("/", 1)[0] + "/" for t in LINT_TARGETS}))
_LINT_TOP_INITS = frozenset(f"{d}__init__.{ext}" for d in _LINT_TOP_DIRS for ext in ("py", "pyi"))
# What rule (a) accepts under `LINT_TARGETS`: Python sources, their stubs,
# and the notebooks ruff checks by default.
_LINT_SUFFIXES = (".py", ".pyi", ".ipynb")


def _impacted_cheap_gate_names(paths: list[str] | None) -> list[str]:
    """The cheap gates a change set can move, in `_CHEAP_GATE_ORDER`.

    Pure — no I/O. The trigger rules are documented in `check_impacted`'s
    docstring. `None` (the path listing failed) selects every gate: fail-closed.
    """
    if paths is None:
        return list(_CHEAP_GATE_ORDER)
    tools = any(_path_moves_tool_verdict(p) for p in paths)
    translations = any(p in _CHEAP_TRANSLATIONS_PATHS or p.startswith(_CHEAP_TRANSLATIONS_PREFIX) for p in paths)
    names: list[str] = []
    if tools:
        names.extend(("ruff_format", "ruff_lint", "mypy"))
    if translations:
        names.append("translations")
    return names


def _impacted_cheap_checks(paths: list[str] | None) -> list[str]:
    """Run the triggered CI-mirrored cheap checks; return the FAILED gate names.

    Names are ordered by `_CHEAP_GATE_ORDER`; `[]` means every selected gate
    passed or none was selected. The check functions are looked up as module
    globals on every call, so a test's `patch.object` applies. Both ruff
    gates are read-only, so running them concurrently is safe. The only side
    effect beyond the tools themselves is `check_translations` regenerating a
    stale `en.json`.
    """
    names = _impacted_cheap_gate_names(paths)
    if not names:
        # Hard guard: `ThreadPoolExecutor(max_workers=0)` raises ValueError.
        _emit("cheap-checks", "SKIP (no Python / lint-config / translations-source change)")
        return []
    spec_for: dict[str, tuple[Callable[..., Any], dict[str, Any]]] = {
        "ruff_format": (check_ruff_format, {}),
        "ruff_lint": (check_ruff_lint, {}),
        "mypy": (check_mypy, {}),
        "translations": (check_translations, {}),
    }
    specs = [(spec_for[name][0], spec_for[name][1], [name]) for name in names]
    results = sorted(_run_cheap_gates_parallel(specs), key=lambda r: _CHEAP_GATE_ORDER.index(r["name"]))
    failed: list[str] = []
    for result in results:
        if result["passed"]:
            continue
        name = result["name"]
        failed.append(name)
        for text in (result.get("detail", ""), result.get("stderr", "")):
            for ln in text.splitlines():
                _emit(name, ln)
        if name in _CHEAP_GATE_HINTS:
            _emit(name, _CHEAP_GATE_HINTS[name])
    if failed:
        _emit("cheap-checks", f"FAIL ({', '.join(failed)})")
    else:
        _emit("cheap-checks", "PASS")
    return failed


def _doc_drift_cmd(paths: list[str], branch: str | None) -> list[str]:
    """The doc-drift command over a change set.

    A subprocess under `VENV_PYTHON`, not an import: the checker needs
    PyYAML, which the interpreter running the gate may not have.
    `--branch` names the task branch whose story may carry `Doc-OK` lines;
    without it the checker reads the current branch.
    """
    cmd = [VENV_PYTHON, str(SCRIPT_DIR / "check_doc_drift.py")]
    if branch:
        cmd.extend(["--branch", branch])
    return [*cmd, "--paths", *paths]


def _impacted_doc_drift(paths: list[str] | None) -> list[str]:
    """Run the doc-drift check on the change set; return `["doc_drift"]` when it fails.

    The checker prints, per stale doc, the two ways out (update the doc, or
    a `Doc-OK` line in the story). An unknown change set (`None`) skips: CI's
    doc-drift job is the backstop.
    """
    if paths is None:
        _emit("doc-drift", "SKIP (the change set could not be computed)")
        return []
    result = _run(_doc_drift_cmd(paths, None))
    if result.returncode == 0:
        _emit("doc-drift", "PASS")
        return []
    for text in (result.stdout, result.stderr):
        for ln in text.splitlines():
            _emit("doc-drift", ln)
    _emit("doc-drift", "FAIL")
    return ["doc_drift"]


# The gate's own sources. The testmon pass leaves `tests/test_quality_gate.py`
# out (it is slow and covers no product line), so a change to any of these
# runs that file outright.
_GATE_SOURCES = frozenset(
    {
        "scripts/qs/quality_gate.py",
        "scripts/qs/targets.py",
        "scripts/qs/check_doc_drift.py",
        "scripts/qs/ci_reconcile_shards.py",
        "scripts/qs/task_names.py",
        "scripts/qs/project_settings.py",
        "scripts/qs/task_base.py",
        "tests/test_quality_gate.py",
    }
)
# The prefix guard's scan of the real tree, with this installation's prefix (QS-547, after <prefix>-548).
_PREFIX_GUARD_TESTS = "tests/qs/test_task_names_project.py"
_BASE_GUARD_TESTS = "tests/qs/test_base_branch_guard.py"
# The modules that read every script as text, which testmon cannot follow: the prefix guard's scans, the main
# guard (`test_only_a_main_stops`, review F-032) and the base guard.
_SCRIPT_GUARD_TESTS = (_BASE_GUARD_TESTS, "tests/qs/test_task_names.py", _PREFIX_GUARD_TESTS)
_TRACES_TESTS = "tests/qs/test_project_traces_project.py"
_GATE_TESTS = "tests/test_quality_gate.py"
_UI_ASSETS_PREFIX = "custom_components/quiet_solar/ui/"
_UI_ASSETS_TESTS = "tests/test_dashboard_rendering.py"


# The modules that read every harness test module as text, which testmon cannot follow: the project-check guard
# and the literal guard (QS-574).
_HARNESS_GUARD_TESTS = ("tests/qs/test_project_check_guard.py", "tests/qs/test_literal_guard.py")
# Every harness run imports the `tests` package, though `targets` classifies it as product (review F-022).
_HARNESS_PACKAGE_INIT = "tests/__init__.py"
_HARNESS_ENV = "harness"
_PRODUCT_ENV = "default"

# A harness selection: `"all"` (one `--testmon-noselect` run of `tests/qs`) or the
# test modules to run after the harness testmon pass.
HarnessSelection = Literal["all"] | list[str]


def _impacted_extra_test_paths(paths: list[str] | None, selection: HarnessSelection | None = None) -> list[str]:
    """The test paths `--impacted` runs outright, because testmon cannot select them.

    testmon fingerprints `.py` files only, so a test that reads another kind
    of file is never selected when that file changes:

    - a dashboard template or card resource under `ui/` →
      `tests/test_dashboard_rendering.py`;
    - a `.py` file under `scripts/qs/` or `tests/qs/` →
      `tests/qs/test_project_traces_project.py`, the ratchet that counts the
      project's traces in the pipeline's files as text, unless the harness
      run takes all of `tests/qs` (`selection`, computed here when the
      caller passes none). `check_pytest_files` runs it in a harness
      invocation.

    And one file the testmon pass ignores by path: a change to the gate's
    own sources → `tests/test_quality_gate.py`.

    The other harness tests are the harness run's (`_impacted_harness`,
    QS-547). `None` (unknown change set) selects everything: fail-closed.
    """
    if paths is None:
        return [_GATE_TESTS, _UI_ASSETS_TESTS]
    non_py = [p for p in paths if not p.endswith(".py")]
    extra: list[str] = []
    if any(p.startswith(("scripts/qs/", "tests/qs/")) and p.endswith(".py") for p in paths):
        if selection is None:
            selection = _harness_selection(paths)
        if selection != "all":
            extra.append(_TRACES_TESTS)
    if any(p in _GATE_SOURCES for p in paths):
        extra.append(_GATE_TESTS)
    if any(p.startswith(_UI_ASSETS_PREFIX) for p in non_py):
        extra.append(_UI_ASSETS_TESTS)
    return extra


def _emit_failed_run(tag: str, result: dict, *, with_ids: bool = True) -> None:
    """Print a failed pytest result under `tag`: its output's tail, its stderr, then its failing ids (QS-569)."""
    for text in (result.get("detail", ""), result.get("stderr", "")):
        for ln in text.splitlines():
            _emit(tag, ln)
    if with_ids:
        for ln in result.get("failed_ids", []):
            _emit(tag, ln)


def _impacted_extra_tests(paths: list[str] | None, selection: HarnessSelection | None = None) -> list[str]:
    """Run the extra test paths, no coverage; return `["extra_tests"]` when they fail."""
    extra = _impacted_extra_test_paths(paths, selection)
    if not extra:
        return []
    _emit("extra-tests", f"running {' '.join(extra)} (changed files testmon cannot follow)")
    result = check_pytest_files(extra)
    if result["passed"]:
        _emit("extra-tests", "PASS")
        return []
    _emit_failed_run("extra-tests", result)
    _emit("extra-tests", f"rerun: python scripts/qs/quality_gate.py --quick {' '.join(extra)}")
    _emit("extra-tests", "FAIL")
    return ["extra_tests"]


# ---------------------------------------------------------------------------
# QS-547: the harness run of `--impacted`
# ---------------------------------------------------------------------------

_WORD_EDGE = r"[A-Za-z0-9_]"


def _string_constants(tree: ast.AST) -> list[str]:
    """Every string constant of `tree` but the docstrings (f-string pieces included)."""
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                docstrings.add(id(first.value))
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings
    ]


def _parse(path: Path) -> ast.Module | None:
    try:
        return ast.parse(path.read_text(encoding="utf-8"))
    except OSError, SyntaxError, ValueError:
        return None


@functools.cache
def _name_pattern(name: str) -> re.Pattern[str]:
    """`name` where no letter, digit or `_` touches it on either side."""
    return re.compile(rf"(?<!{_WORD_EDGE}){re.escape(name)}(?!{_WORD_EDGE})")


class _Texts(NamedTuple):
    """A module's string constants (docstrings left out), joined once, and as stripped pieces."""

    joined: str
    pieces: frozenset[str]


def _texts(tree: ast.AST) -> _Texts:
    constants = _string_constants(tree)
    return _Texts("\n".join(constants), frozenset(text.strip("/") for text in constants))


@functools.cache
def _import_pattern(rel: str) -> re.Pattern[str]:
    """The script `rel` (relative to `scripts/qs`) imported by name in code held by a string (review F-002).

    `import <module>` and `from <module> import …`, and for a module in a
    package, `from <package> import …, <name>, …`. An `__init__.py` is its
    package.
    """
    dotted = rel.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
    forms = [rf"\bimport\s+{re.escape(dotted)}(?!\w)", rf"\bfrom\s+{re.escape(dotted)}\s+import\b"]
    if "." in dotted:
        package, name = dotted.rsplit(".", 1)
        forms.append(rf"\bfrom\s+{re.escape(package)}\s+import\s+[^\n;]*?(?<![\w.]){re.escape(name)}(?!\w)")
    return re.compile("|".join(forms))


def _names_script(texts: _Texts, rel: str, unique: bool) -> bool:
    """Whether `texts` name the script `rel` (relative to `scripts/qs`), to run or to import it.

    By its relative path; by its basename when that basename is unique under
    `scripts/qs`; else by its basename together with its directory's name as
    another piece (`HARNESS_SCRIPTS / "launchers" / "sessions.py"`); each at
    a word boundary. An `__init__.py` never matches by basename. Or by an
    import of it written in a string, which a child process runs.
    """

    def holds(name: str) -> bool:
        return name in texts.joined and _name_pattern(name).search(texts.joined) is not None

    if "import" in texts.joined and _import_pattern(rel).search(texts.joined):
        return True
    if "/" in rel and holds(rel):
        return True
    base = rel.rsplit("/", 1)[-1]
    if base == "__init__.py" or not holds(base):
        return False
    if unique or "/" not in rel:
        return True
    directory = rel.rsplit("/", 1)[0].rsplit("/", 1)[-1]
    return any(piece == directory or piece.endswith("/" + directory) for piece in texts.pieces)


def _import_base(node: ast.ImportFrom, module: Path, root: Path, package: str) -> tuple[Path, list[str]] | None:
    """Where `from … import …` in `module` looks: `(directory, module parts)`, or None outside `package`.

    A relative import counts from `module`'s directory; an absolute one must
    start with `package` (dotted, `""` for top-level modules), which maps to
    `root`.
    """
    if node.level:
        base = module.parent
        for _ in range(node.level - 1):
            base = base.parent
        return base, node.module.split(".") if node.module else []
    if not node.module:
        return None
    names = node.module.split(".")
    prefix = package.split(".") if package else []
    if names[: len(prefix)] != prefix:
        return None
    return root, names[len(prefix) :]


def _module_files(base: Path, parts: list[str]) -> list[Path]:
    """The files that the module `parts` under `base` can be: `<x>.py` or `<x>/__init__.py`."""
    if not parts:
        candidates = [base / "__init__.py"]
    else:
        target = base.joinpath(*parts)
        candidates = [target.with_suffix(".py"), target / "__init__.py"]
    return [candidate for candidate in candidates if candidate.is_file()]


def _import_targets(root: Path, module: Path, tree: ast.Module, package: str = "") -> set[Path]:
    """The files under `root` that `module` imports, at top level and in functions.

    `package` is the dotted name of `root` (`""` for `scripts/qs`, whose
    modules are imported by bare name; `tests.qs` for the tests). `from a
    import x` also names `a/x.py` when it exists, and `a.b` names the
    package `a/__init__.py` as well, which Python runs first.
    """
    found: set[Path] = set()
    prefix = package.split(".") if package else []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names = alias.name.split(".")
                if names[: len(prefix)] == prefix:
                    parts = names[len(prefix) :]
                    # `import a.b` runs `a/__init__.py` too (review F-021).
                    for depth in range(1, len(parts) + 1):
                        found.update(_module_files(root, parts[:depth]))
        elif isinstance(node, ast.ImportFrom):
            where = _import_base(node, module, root, package)
            if where is None:
                continue
            base, parts = where
            for depth in range(1, len(parts) + 1):
                found.update(_module_files(base, parts[:depth]))
            if not parts:
                found.update(_module_files(base, parts))
            for alias in node.names:
                found.update(_module_files(base, [*parts, alias.name]))
    return found


def _subprocess_closure_tests(changed: list[str], root: Path) -> list[str]:
    """The `tests/qs` modules that run a script whose closure holds a changed `scripts/qs` module (D4).

    A changed module reaches itself and every script that imports it (an
    `import` anywhere in the file) or runs it (a string constant, not a
    docstring, that names `<script>.py` at a word boundary), directly or
    not. A test module is selected when one of its string constants names
    one of those scripts, or imports it in code a child process runs; a
    helper (`_*.py`, `conftest.py`) that does passes the selection to the
    modules that import it, and a conftest to the test modules below it.
    Pure: it reads the tree under `root`, and returns repository-relative
    paths, sorted.
    """
    scripts = root / "scripts" / "qs"
    tests = root / "tests" / "qs"
    prefix = "scripts/qs/"
    changed_rels = sorted({p[len(prefix) :] for p in changed if p.startswith(prefix) and p.endswith(".py")})
    if not changed_rels:
        return []
    files = sorted(scripts.rglob("*.py")) if scripts.is_dir() else []
    rels = {f: f.relative_to(scripts).as_posix() for f in files}
    every_rel = {*rels.values(), *changed_rels}
    basenames: dict[str, int] = {}
    for rel in every_rel:
        base = rel.rsplit("/", 1)[-1]
        basenames[base] = basenames.get(base, 0) + 1

    def unique(rel: str) -> bool:
        return basenames.get(rel.rsplit("/", 1)[-1], 0) <= 1

    # affected_by[x] = the scripts that change when x changes
    affected_by: dict[str, set[str]] = {}
    for module, rel in rels.items():
        tree = _parse(module)
        if tree is None:
            continue
        for target in _import_targets(scripts, module, tree):
            affected_by.setdefault(rels[target], set()).add(rel)
        texts = _texts(tree)
        for other in every_rel:
            if other != rel and _names_script(texts, other, unique(other)):
                affected_by.setdefault(other, set()).add(rel)
    reached = set(changed_rels)
    todo = list(changed_rels)
    while todo:
        for nxt in affected_by.get(todo.pop(), set()) - reached:
            reached.add(nxt)
            todo.append(nxt)

    if not tests.is_dir():
        return []
    test_files = sorted(tests.rglob("*.py"))
    trees = {f: tree for f in test_files if (tree := _parse(f)) is not None}

    def is_helper(path: Path) -> bool:
        return path.name.startswith("_") or path.name == "conftest.py"

    naming: set[Path] = set()
    for f, tree in trees.items():
        texts = _texts(tree)
        if any(_names_script(texts, r, unique(r)) for r in reached):
            naming.add(f)
    selected = {f for f in naming if not is_helper(f)}
    carriers = [f for f in naming if is_helper(f)]
    seen = set(carriers)
    imports = {f: _import_targets(tests, f, tree, "tests.qs") for f, tree in trees.items()} if carriers else {}
    while carriers:
        helper = carriers.pop()
        if helper.name == "conftest.py":
            users = {f for f in test_files if f.is_relative_to(helper.parent) and f != helper}
        else:
            users = {f for f, targets_of in imports.items() if helper in targets_of}
        for user in users:
            if is_helper(user):
                if user not in seen:
                    seen.add(user)
                    carriers.append(user)
            else:
                selected.add(user)
    return sorted(f.relative_to(root).as_posix() for f in selected if f.name.startswith("test_"))


def _harness_selection(paths: list[str] | None, root: Path = REPO_ROOT) -> HarnessSelection:
    """What the harness run selects beyond testmon, for the change set `paths` (D4, D15).

    `"all"` for an unknown change set, for a non-Python factory path or a
    doc under `docs/agents/` (testmon cannot follow them), and when the
    selection holds at least half of the `test_*.py` modules under
    `tests/qs`. Else the selected modules: the guard modules when a
    `scripts/qs` module changed (they read every script as text), the
    modules of the subprocess closure (`_subprocess_closure_tests`), and
    the project-check guard and the literal guard when a `tests/qs` module
    changed (they read the modules as text).
    """
    if paths is None:
        return "all"
    non_py = [p for p in paths if not p.endswith(".py")]
    if any(targets.classify(p) == "factory" or p.startswith("docs/agents/") for p in non_py):
        return "all"
    tests = root / _HARNESS_TESTS
    candidates: list[str] = []
    if any(p.startswith("scripts/qs/") and p.endswith(".py") for p in paths):
        candidates += _SCRIPT_GUARD_TESTS
        candidates += _subprocess_closure_tests(paths, root)
    if any(p.startswith(_HARNESS_TESTS + "/") and p.endswith(".py") for p in paths):
        candidates += _HARNESS_GUARD_TESTS
    selected = sorted({c for c in candidates if (root / c).is_file()})
    total = len(list(tests.rglob("test_*.py"))) if tests.is_dir() else 0
    if selected and 2 * len(selected) >= total:
        return "all"
    return selected


def _harness_runs(paths: list[str] | None) -> bool:
    """Whether `--impacted` runs the harness pass for the change set `paths`: what `_harness_selection` can
    select, and `tests/__init__.py`, which every harness run imports."""
    if paths is None:
        return True
    return any(
        targets.classify(p) in ("factory", "unknown") or p.startswith("docs/agents/") or p == _HARNESS_PACKAGE_INIT
        for p in paths
    )


def _testmon_cmd_tail() -> list[str]:
    """The flags a testmon run shares with the product pass: count-style progress, its workers."""
    tail = ["-q", "-o", "console_output_style=count"]
    workers = _pytest_workers()
    if workers is not None:
        tail.extend(["-n", workers])
    return tail


def _harness_testmon_cmd(*, select: bool) -> list[str]:
    """The harness testmon pass on `tests/qs`, env `harness`; `select=False` runs every test, data refreshed."""
    flags = ["--testmon", f"--testmon-env={_HARNESS_ENV}"]
    if not select:
        flags.append("--testmon-noselect")
    return _harness_cmd([_HARNESS_TESTS], *flags, *_testmon_cmd_tail())


def _fmt_local(stamp: object) -> str | None:
    """`stamp` (a UNIX time) as local `YYYY-MM-DD HH:MM`, or None when it is not a number."""
    if isinstance(stamp, bool) or not isinstance(stamp, int | float):
        return None
    try:
        return datetime.fromtimestamp(stamp).strftime("%Y-%m-%d %H:%M")
    except OverflowError, OSError, ValueError:
        return None


def _main_checkout_seed_marker() -> dict | None:
    """The seed marker of the main checkout (D17); None when it or the main checkout cannot be read."""
    try:
        import project_settings  # type: ignore[import-not-found]  # noqa: PLC0415

        main = project_settings.main_checkout_of(REPO_ROOT)
    except Exception:  # noqa: BLE001 — a failed lookup is a missing marker
        return None
    if main is None:
        return None
    return _read_seed_marker(Path(main) / SEED_STATUS.name)


def _report_main_seed() -> None:
    """Print what the main checkout's seed marker says about the harness tests (D17); never fails."""
    marker = _main_checkout_seed_marker()
    if marker is None:
        return
    state = marker.get("state")
    if state == _SEED_STATE_RUNNING:
        pid = marker.get("pid")
        if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 and _pid_alive(pid):
            _emit("harness", "the main checkout's seed is still running: its harness result is not known yet")
        return
    if state != _SEED_STATE_OK:
        return
    code = marker.get("harness_returncode")
    red = isinstance(code, int) and not isinstance(code, bool) and code != 0
    problem = marker.get("harness_problem")
    if not (red or problem):
        return
    finished = _fmt_local(marker.get("finished"))
    when = f"finished {finished}" if finished else "finished at an unknown time"
    what = f"exit {code}" if red else str(problem)
    _emit(
        "harness",
        f"FAIL ({what}) in the main checkout's last seed, {when}; "
        f"it clears with a seed on the main checkout: {_SEED_TESTMON_CMD}",
    )


def _impacted_harness(paths: list[str] | None, selection: HarnessSelection | None = None) -> list[str]:
    """The harness run of `--impacted`, after the product tail; `["harness_tests"]` when it fails (D12).

    It first prints the main checkout's seed marker (D17). Then, when the
    change set calls for it (`_harness_runs`): one `--testmon-noselect` run
    of `tests/qs` when the selection is `"all"` or the `harness` environment
    has no rows yet (a cold environment is never read as "nothing to run");
    else the harness testmon pass, then the selected modules in a plain run.
    """
    _report_main_seed()
    if not _harness_runs(paths):
        return []
    if selection is None:
        selection = _harness_selection(paths)
    if selection != "all" and not _testmon_env_seeded(TESTMON_DATA, _HARNESS_ENV):
        _emit("harness", "no harness testmon data yet: running all of tests/qs once")
        selection = "all"
    runs: list[list[str]] = []
    if selection == "all":
        _emit("harness", "running all of tests/qs (testmon env harness, nothing deselected)")
        runs.append(_harness_testmon_cmd(select=False))
    else:
        _emit("harness", "selecting harness tests (testmon env harness)")
        runs.append(_harness_testmon_cmd(select=True))
        if selection:
            _emit("harness", f"running {' '.join(selection)} (scripts they run, files testmon cannot follow)")
            runs.append(_harness_cmd(selection, *_testmon_cmd_tail()))
    passed = True
    failed_ids: list[str] = []
    for cmd in runs:
        result = _stream_pytest(cmd, total_tests=_LEARN_FROM_STREAM)
        if not result["passed"]:
            passed = False
            _emit_failed_run("harness", result, with_ids=False)
            failed_ids.extend(result.get("failed_ids", []))
    if passed:
        _emit("harness", "PASS")
        return []
    # QS-569 D6: every run's failing tests together, after their output.
    for ln in failed_ids:
        _emit("harness", ln)
    _emit("harness", _HARNESS_HINT)
    _emit("harness", "FAIL")
    return ["harness_tests"]


def _with_side_checks(rc: int, failed: list[str]) -> int:
    """Fold the side checks' verdict into the tail's exit code.

    A side failure turns a 0 into 1; a non-zero tail code keeps its meaning
    (a test or coverage failure). Either way the verdict is the LAST line of
    the output, so it is not lost above the testmon output or after the
    non-`.py` exit's PASS line.
    """
    if not failed:
        return rc
    joined = ", ".join(failed)
    if rc == 0:
        _emit("impacted", f"FAIL (checks failed: {joined})")
        return 1
    _emit("impacted", f"note: checks also failed: {joined}")
    return rc


# ---------------------------------------------------------------------------
# QS-332 (B1): the lane check
# ---------------------------------------------------------------------------

# Label marker-file cache: keyed on (issue, branch), 10-minute TTL,
# `_is_ci()` bypass. Kept over review SG2-02's drop suggestion — a network
# call in the `--impacted` pre-commit hot loop is exactly the class of
# cost QS-290 spent a task TTL-caching.
LANE_CACHE_FILE = REPO_ROOT / ".lane_check_cache"
_LANE_CACHE_TTL_S = 600.0

# Bound on the `gh issue view` label fetch (review-fix #01): it sits on
# the `--impacted` pre-commit hot path, and with a half-dead network
# (VPN drop, dead DNS — the QS-276 S1 scenario) and a cold/expired cache
# an unbounded call hangs the sub-15s gate indefinitely. A timeout
# surfaces as rc 124 → the normal `!= 0 → None → local warn+skip` path.
_LANE_GH_TIMEOUT_S = 10.0


class LaneCheckResult(NamedTuple):
    """`_check_lane_targets`'s verdict. The helper never exits and never
    prints; its two callers (`--impacted`, `--lane-check`) map the result
    via `_emit_lane_check`: `declaration_missing` → gate failure,
    `warning`/`fyi` → printed to stderr.

    `declaration_missing` carries anything that must FAIL the gate: a
    missing/inconsistent declaration, or the CI fail-closed arm of a
    `gh`/git failure. `warning` carries the cross-target text — or the
    local warn-and-skip notice. `fyi` carries the unknown-path lines.
    """

    declaration_missing: str | None = None
    warning: str | None = None
    fyi: str | None = None


def _resolve_lane_issue(branch_override: str | None = None) -> tuple[int, str] | None:
    """Resolve `(issue, branch)` from `<prefix>_<N>`, or None (→ check skipped).

    CI fallback (review N-1, found independently by three reviewers): a
    `pull_request` checkout is a detached merge ref where
    `git branch --show-current` is empty, which would silently no-op the
    check in CI. When it yields nothing AND `_is_ci()`, fall back to the
    `--branch` value the workflow step passes (`${{ github.head_ref }}` —
    the PR's source branch on every `pull_request` event). Locally the
    override is ignored: not a task branch means nothing to enforce.

    QS-521 D9: a branch that has not the shape of a task branch under some
    prefix gives None before any settings file is read; else the prefix is
    the one the settings of the gate's repository (`REPO_ROOT`) give, and
    `project_settings.SettingsError` is raised to the caller.
    """
    result = _run(["git", "branch", "--show-current"])
    branch = result.stdout.strip() if result.returncode == 0 else ""
    if not branch and _is_ci() and branch_override:
        branch = branch_override.strip()
    # ASCII digits only, matched in full (review-fix #01): `int()` accepts
    # underscore digit-grouping, so `<prefix>_332_2` (a plausible "second attempt"
    # branch) parsed as issue #3322 and the gate enforced the WRONG issue's
    # declaration. Imported here, not at load time: a gate copied without its
    # siblings must still load (tests/test_quality_gate.py).
    import task_names  # type: ignore[import-not-found]  # noqa: PLC0415

    if not task_names.is_task_dir_shape(branch):
        return None
    issue = task_names.names(REPO_ROOT).issue_from_branch(branch)
    return None if issue is None else (issue, branch)


def _read_lane_label_cache(issue: int, branch: str) -> list[str] | None:
    if _is_ci():
        return None
    try:
        data = json.loads(LANE_CACHE_FILE.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    if data.get("issue") != issue or data.get("branch") != branch:
        return None
    ts = data.get("time")
    now = time.time()
    # A future stored `time` field (clock skew) or an expired TTL both
    # mean "fetch". (The check reads the JSON field, not the file mtime.)
    if not isinstance(ts, (int, float)) or ts > now or now - ts > _LANE_CACHE_TTL_S:
        return None
    labels = data.get("labels")
    if not isinstance(labels, list) or not all(isinstance(lb, str) for lb in labels):
        return None
    return labels


def _fetch_lane_labels(issue: int, branch: str) -> list[str] | None:
    """The issue's label names, TTL-cached; None = `gh` unavailable/failed.

    ONLY complete declarations are cached, so a backfill-then-re-run can
    never be re-failed by a stale cache. The answer, a failure included, is
    kept for the rest of the process (QS-540 D15): the gate's base and the
    lane check read the labels once.
    """
    key = (issue, branch)
    if key not in _LANE_LABELS:
        _LANE_LABELS[key] = _read_lane_labels(issue, branch)
    return _LANE_LABELS[key]


def _read_lane_labels(issue: int, branch: str) -> list[str] | None:
    """`_fetch_lane_labels` without the process's memo."""
    cached = _read_lane_label_cache(issue, branch)
    if cached is not None:
        return cached
    try:
        result = _run(
            ["gh", "issue", "view", str(issue), "--json", "labels"],
            timeout=_LANE_GH_TIMEOUT_S,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    try:
        # `or []` (QS-332 review-fix #03): a `"labels": null` response is
        # readable — it means "no labels", which the declaration check
        # then fails on its own merits (actionable). Routing it through
        # the `TypeError` arm to `None` claimed `gh` was UNAVAILABLE and
        # degraded to warn+skip locally / fail-closed in CI instead.
        labels = [lb["name"] for lb in json.loads(result.stdout).get("labels") or []]
    except json.JSONDecodeError, TypeError, KeyError, AttributeError:
        # `AttributeError` (QS-332 review-fix #04): a non-dict top-level
        # value (`null`, `[]`, `42`) makes `.get` raise, which used to
        # escape this guard as a raw traceback.
        return None
    ok, _missing, _message = targets.validate_declaration(labels)
    if ok and not _is_ci():
        try:
            LANE_CACHE_FILE.write_text(
                json.dumps({"issue": issue, "branch": branch, "labels": labels, "time": time.time()}),
                encoding="utf-8",
            )
        except OSError:
            pass
    return labels


def _lane_unavailable(reason: str, fyi: str | None) -> LaneCheckResult:
    """Map an unreadable input (gh failure / git failure): local warn +
    skip (offline must not brick the gate); CI fail closed — CI has a
    guaranteed token and network, so a failure there is a real error and
    a silent skip would disable the one enforcement QS-332 adds
    (review PC-02)."""
    if _is_ci():
        return LaneCheckResult(
            declaration_missing=f"lane check: {reason} — failing closed in CI",
            fyi=fyi,
        )
    return LaneCheckResult(warning=f"lane check: {reason} — skipping (local)", fyi=fyi)


def _check_lane_targets(branch_override: str | None = None) -> LaneCheckResult:
    """Steps 0-4 of the QS-332 lane check. Never exits, never prints.

    Skipped (all-None result) when no `<prefix>_<N>` issue is resolvable —
    checked FIRST, so a non-task branch pays no git calls. The change
    set is tracked files only (`_change_set`); a git failure — `None` —
    gets exactly the `gh`-failure treatment: local warn + skip, CI fail
    closed.
    """
    # Imported here, not at load time: a gate copied without its siblings must still load.
    import project_settings  # type: ignore[import-not-found]  # noqa: PLC0415

    try:
        resolved = _resolve_lane_issue(branch_override)
    except project_settings.SettingsError as exc:
        return LaneCheckResult(declaration_missing=f"lane check FAILED: bad project settings — {exc}")
    if resolved is None:
        return LaneCheckResult()
    issue, branch = resolved

    changed_files = _change_set(untracked=False)
    if changed_files is None:
        return _lane_unavailable("the change set could not be computed (git failure)", None)

    # Step 0 — classify every changed file; `unknown` fallthrough paths
    # print as an FYI so the fail-open set stays visible (review PC-09).
    classified = [(path, targets.classify(path)) for path in changed_files]
    unknown = [path for path, cls in classified if cls == "unknown"]
    fyi = None
    if unknown:
        fyi = (
            "lane check FYI: unclassified path(s) — fail-open by design; a "
            "recurring path deserves a one-line targets.py classification PR:\n"
            + "\n".join(f"  - {path}" for path in unknown)
        )

    # Step 1 — the declared target: branch → issue → labels.
    labels = _fetch_lane_labels(issue, branch)
    if labels is None:
        # Step 2 — gh unavailable/failing.
        return _lane_unavailable(f"could not fetch labels for issue #{issue}", fyi)

    # Step 3 — labels readable but declaration missing/incomplete → FAIL
    # with the exact backfill commands.
    ok, _missing, message = targets.validate_declaration(labels)
    if not ok:
        text = (
            f"lane check FAILED: issue #{issue} has no complete lane declaration "
            f"(QS-332: every task is born in exactly one lane).\n" + message.replace("<N>", str(issue))
        )
        return LaneCheckResult(declaration_missing=text, fyi=fyi)

    # Step 4 — classify the change set against the declared target.
    declared = targets.parse_axes(labels)["target"]
    opposite = "product" if declared == "factory" else "factory"
    crossing = [path for path, cls in classified if cls == opposite]
    warning = None
    if crossing:
        # LOUD, repeats by design on every run (review R2-05): no waiver,
        # no acknowledgment state. Never a failure — user ruling: purpose,
        # not path, is the classifier.
        warning = (
            "=" * 66
            + "\nLANE WARNING: this task declares target:"
            + declared
            + f" but the diff\ntouches {opposite}-classified files:\n"
            + "\n".join(f"  - {path}" for path in crossing)
            + f"\nVerify these serve the declared {declared} purpose (purpose, not"
            "\npath, is the classifier). If the " + opposite + "-side portion is substantial,"
            "\nthe recommended remedy is to split the issue: file a separate "
            + opposite
            + "\ntask and move those changes there (see docs/workflow/lane-model.md)."
            "\nThis warning never fails the gate; a path that KEEPS warning"
            "\nwrongly earns a targets.py carve-out PR.\n" + "=" * 66
        )
    return LaneCheckResult(warning=warning, fyi=fyi)


def _emit_lane_check(result: LaneCheckResult) -> int:
    """Map a `LaneCheckResult` at a call site: `fyi`/`warning` to stderr
    (never stdout), `declaration_missing` to stderr + rc 1."""
    for text in (result.fyi, result.warning):
        if text:
            print(text, file=sys.stderr)
    if result.declaration_missing:
        print(result.declaration_missing, file=sys.stderr)
        return 1
    return 0


def run_lane_check(branch_override: str | None) -> int:
    """The `--lane-check` subcommand (reviews CR-3 + N-1): lane steps 0-4
    only — no pytest, no coverage. In CI the warning is additionally
    surfaced machine-owned via `GITHUB_STEP_SUMMARY` (review N-4)."""
    result = _check_lane_targets(branch_override)
    rc = _emit_lane_check(result)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if result.warning and summary_path:
        try:
            with open(summary_path, "a", encoding="utf-8") as fh:
                fh.write("## Lane note\n\n```\n" + result.warning + "\n```\n")
        except OSError:
            pass
    return rc


def _testmon_schema_version() -> int | None:
    """The DB schema version (`PRAGMA user_version`) the installed testmon
    expects, probed in VENV_PYTHON — the interpreter pytest actually runs
    under (mirroring `_testmon_available`). Returns None when testmon is not
    importable there or the constant is unreadable, so callers fall back to
    leaving the DB untouched rather than purging on an unknown.
    """
    res = _run([VENV_PYTHON, "-c", "import testmon.db as d; print(int(d.DATA_VERSION))"])
    if res.returncode != 0:
        return None
    try:
        return int(res.stdout.strip())
    except TypeError, ValueError:
        return None


def _purge_testmon_db(reason: str) -> None:
    """Unlink `.testmondata` AND its SQLite WAL/SHM sidecars so the next run
    rebuilds from scratch (select-all).

    QS-278 review-fix #01-2: the `-wal` / `-shm` sidecars must go too. A fresh
    `.testmondata` opened against an orphaned `-wal` can replay stale WAL
    frames or raise, so a corrupt-DB recovery that left them behind merely
    relocated the breakage to the next run. `missing_ok=True` everywhere
    (QS-276 N6): a file that vanishes between probe and unlink (a concurrent
    run / another worktree) already satisfies the select-all intent.
    """
    _emit("impacted", f"{reason} — removing .testmondata (+WAL/SHM) to force select-all")
    TESTMON_DATA.unlink(missing_ok=True)
    for suffix in ("-wal", "-shm"):
        (TESTMON_DATA.parent / (TESTMON_DATA.name + suffix)).unlink(missing_ok=True)


def _ensure_testmon_db_safe() -> None:
    """Purge `.testmondata` (+WAL/SHM) when it is unusable as an INCREMENTAL
    baseline, so testmon rebuilds cleanly and `check_impacted`'s absence→reset
    branch clears the accumulated `--cov-append` coverage. Two purge triggers:

    1. **Not a readable SQLite DB** — a genuinely corrupt / partially-written
       / non-SQLite file (a killed run, a path relocation) raises
       `sqlite3.DatabaseError`. (QS-276)
    2. **Schema-version mismatch** (QS-278 review-fix #01-1) — testmon normally
       rebuilds IN PLACE on a `PRAGMA user_version` mismatch (e.g. after a
       testmon version bump), leaving the file present, so
       `TESTMON_DATA.exists()` stays True and the coverage reset would be
       skipped while a select-all runs and `--cov-append`s fresh coverage onto
       STALE accumulated `.coverage` — masking a genuine changed-line gap.
       Detecting the mismatch up front and purging unifies every select-all
       trigger behind the absence→reset path.

    QS-276 review-fix SF1: `sqlite3.OperationalError` ("database is locked")
    is a *subclass* of `sqlite3.DatabaseError`. A VALID DB that is transiently
    locked by a concurrent `--seed-testmon` / `--impacted` run must NOT be
    deleted — wiping it (and its sidecars) would corrupt that live run's
    baseline. So catch `OperationalError` FIRST and leave everything intact;
    the schema probe is skipped too (we could not read it under the lock
    anyway). Only a genuine corruption or a confirmed schema mismatch purges.
    """
    if not TESTMON_DATA.exists():
        # QS-283 A2: the primary is gone but its `-wal`/`-shm` sidecars may
        # linger — a tool-reachable state, NOT just a manual-`rm` artifact:
        # `_purge_testmon_db` unlinks the primary BEFORE its sidecars, so a
        # run killed mid-purge leaves exactly absent-primary + orphan-sidecar.
        # testmon would then reopen an empty DB against a stale WAL and select
        # `0 tests` (the QS-281 dead end). Unlink the orphans so the next
        # `pytest --testmon` rebuilds cleanly (select-all). Reuse the same
        # suffix loop as `_purge_testmon_db`; `missing_ok=True` (N6) tolerates
        # a sidecar vanishing under a concurrent run.
        for suffix in ("-wal", "-shm"):
            (TESTMON_DATA.parent / (TESTMON_DATA.name + suffix)).unlink(missing_ok=True)
        return
    try:
        conn = sqlite3.connect(str(TESTMON_DATA))
        try:
            stored = int(conn.execute("PRAGMA user_version").fetchone()[0])
        finally:
            conn.close()
    except sqlite3.OperationalError as exc:
        # Valid-but-busy (locked) — leave it; testmon handles the lock.
        _emit("impacted", f".testmondata is locked/busy — leaving intact ({exc})")
        return
    except sqlite3.DatabaseError:
        _purge_testmon_db("corrupt .testmondata detected")
        return

    expected = _testmon_schema_version()
    if expected is not None and stored != expected:
        _purge_testmon_db(f"testmon schema-version mismatch (db={stored}, expected={expected})")


def _reset_coverage_data() -> None:
    """Erase the accumulated coverage data before a fresh select-all baseline.

    QS-278: `--impacted` runs with `--cov-append`, so coverage accumulates
    across inner-loop invocations (keeping the changed-line verdict correct
    when testmon reselects 0 tests). That accumulation must be reset
    whenever testmon is about to select *all* tests — a first-ever run, a
    rebuilt/purged `.testmondata`, or a schema-version mismatch (see
    `_ensure_testmon_db_safe`) — otherwise stale coverage from an earlier
    branch state could mask a genuine gap. A select-all run rewrites the full
    picture from scratch, so a clean slate here is both safe and necessary.
    Removes the primary `.coverage` plus any leftover xdist per-worker shards.

    QS-278 review-fix #01-5: the shard glob is resolved from `COVERAGE_DATA`'s
    OWN directory, never a separately-resolved root, so the primary file and
    its `.coverage.*` shards can never target divergent dirs. Single-writer
    assumption (see the `COVERAGE_XML` note): at most one `--impacted` runs per
    worktree at a time, so the glob-then-unlink need not be atomic.
    """
    COVERAGE_DATA.unlink(missing_ok=True)
    for shard in COVERAGE_DATA.parent.glob(COVERAGE_DATA.name + ".*"):
        shard.unlink(missing_ok=True)


def _clean_orphan_cov_shards() -> None:
    """Remove pre-existing `.coverage.*` xdist shards (NEVER the combined
    `.coverage`) at the top of the normal incremental `--impacted` path.

    QS-283 A1: a killed / crashed `--impacted` run leaves per-worker coverage
    shards (`.coverage.<host>.<pid>.*`) that never got combined into the
    primary `.coverage`. The next `--cov-append` run would fold those STALE
    fragments into `coverage.xml`, so a line covered only by an old branch
    state appears "covered" now ("partial coverage appears" in the QS-281
    transcript). Reaping the orphan shards before the run removes that false
    signal while preserving the combined `.coverage` so the warm-baseline
    accumulation model (QS-278) still works.

    Reuses the SAME glob expression as `_reset_coverage_data`
    (`COVERAGE_DATA.parent.glob(COVERAGE_DATA.name + ".*")`) so the two helpers
    never drift into divergent shard-matching rules — they differ ONLY in
    whether the primary `.coverage` is also unlinked (here it is not). The
    glob `.coverage.*` does not match the bare `.coverage`, so the combined
    file always survives. Called BEFORE the testmon/cov pytest subprocess
    spawns, so it can never reap a live worker's shard mid-run (single-writer
    assumption, same as `_reset_coverage_data` / `COVERAGE_XML`).
    """
    for shard in COVERAGE_DATA.parent.glob(COVERAGE_DATA.name + ".*"):
        shard.unlink(missing_ok=True)


def _rebuild_testmon_baseline() -> None:
    """Purge `.testmondata` (+WAL/SHM) and the accumulated coverage, for the self-heal of `--impacted`.

    The next `pytest --testmon` pass then selects every test and appends its
    coverage to an empty store: no stale baseline is left to under-select, no
    orphan shard to fold back in.
    """
    _purge_testmon_db("rebuilding testmon baseline")
    _reset_coverage_data()


def _build_testmon_cmd() -> list[str]:
    """Build the single-process testmon selection + coverage pytest argv.

    Design A preferred path (Task 2 confirmed testmon ⊕ pytest-cov share
    one process): the testmon-selected tests run under `--cov=<package>`,
    the leading empty `--cov-report=` clears pytest.ini's term default
    before the XML report, and there is NO `--cov-fail-under` — the 100%
    verdict is delegated to diff-cover on the changed lines only (a
    whole-tree subset run is always <100% and would otherwise fail before
    diff-cover runs). testmon attributes per-test coverage correctly across
    xdist workers, so the pass runs in parallel.
    """
    cmd = [
        VENV_PYTHON,
        "-m",
        "pytest",
        "--testmon",
        # QS-276 review-fix MF1: keep the slow testmon SELF-tests (the
        # real-subprocess git-init + nested-pytest cases in
        # tests/test_quality_gate.py) out of the inner loop WITHOUT
        # deselecting the shared `integration` marker. The earlier
        # `-m "not integration"` (review-fix N5) was wrong: ~9 DOMAIN
        # integration test files (charger rebalancing, solver forecast,
        # constraint boundaries, …) carry that marker AND exercise
        # `custom_components/quiet_solar`. Deselecting them meant a
        # production line covered ONLY by a domain integration test ran
        # zero times → 0% in coverage.xml → diff-cover FAIL the dev could
        # never clear locally. Ignoring by PATH targets only the
        # self-tests (which never cover production code, so the diff-cover
        # verdict is unaffected) and leaves every domain test selectable.
        f"--ignore={TESTS_DIR / 'test_quality_gate.py'}",
        # QS-547: the harness tests have their own pass, env `harness`.
        _HARNESS_IGNORE,
        f"--cov={SRC_DIR}",
        # QS-278: accumulate coverage across inner-loop runs. testmon
        # reselects 0 tests for a no-op re-run and only an edit's subset for
        # an incremental change; `--cov-append` keeps the prior runs'
        # coverage so the diff-cover changed-line verdict (vs origin/<base>)
        # stays correct without re-running the whole impacted set every
        # time. The data is reset on a fresh select-all baseline so it can't
        # grow stale across unrelated branch states.
        "--cov-append",
        "--cov-report=",
        f"--cov-report=xml:{COVERAGE_XML}",
        # QS-290 (S-5): `_testmon_cmd_tail` prints `[current/total]` instead of
        # `[NN%]` so `_stream_pytest` can read the SELECTED-test denominator off
        # the run itself. This replaced a whole-tree `--collect-only` subprocess
        # that cost ~30% of the whole zero-work gate AND produced the wrong
        # number for this path (`done (0/6912)` — the tree, not the selection).
        *_testmon_cmd_tail(),
    ]
    return cmd


def _build_diff_cover_cmd(base: str) -> list[str]:
    """Build the diff-cover argv asserting changed lines are 100% covered.

    QS-276 review-fix SF-A (#04): `--include-untracked` so a brand-new,
    not-yet-`git add`-ed source file with an untested function is counted
    as changed lines (diff-cover 10.3.0 defaults to excluding untracked
    files, which made the dominant inner-loop case — new code starts
    untracked — score a vacuous 100% PASS before staging, defeating AC#6
    locally).
    """
    return [
        *_DIFF_COVER_CMD,
        str(COVERAGE_XML),
        f"--compare-branch={base}",
        "--include-untracked",
        "--fail-under=100",
    ]


# QS-276 review-fix NH2 (#03): single source of truth for the reseed command.
_SEED_TESTMON_CMD = "python scripts/qs/quality_gate.py --seed-testmon"


def _emit_reseed_guidance() -> None:
    """Emit the reseed hint on a diff-cover coverage failure.

    QS-276 review-fix SF-B (#04): the previous "baseline stale" branch was
    removed. diff-cover's pinned default uses three-dot range notation
    (`merge-base(base, HEAD)...HEAD`), so an advanced `origin/<base>` does
    NOT inflate the changed-line set — the staleness false-FAIL it guarded
    against cannot occur, and the branch only mislabeled genuine
    uncovered-line failures. This single hint remains useful because
    testmon's *selection* (vs the seeded baseline) is independent of
    diff-cover's range: a stale baseline can still under-select, so a
    reseed is a reasonable thing to suggest on any coverage failure.
    """
    _emit(
        "impacted",
        f"hint: if a changed line looks covered but failed, your testmon baseline "
        f"may be stale — reseed with `{_SEED_TESTMON_CMD}` and re-run",
    )


# QS-283 A4: verdicts returned by `_run_impacted_pass`. Only
# `changed_lines_uncovered` on an incremental run is self-heal-retriable;
# every other non-pass verdict is a genuine, non-retriable failure.
_IMPACTED_PASS = "pass"
_IMPACTED_TESTS_FAILED = "tests_failed"
_IMPACTED_NO_COVERAGE_XML = "no_coverage_xml"
_IMPACTED_DIFF_COVER_TIMEOUT = "diff_cover_timeout"
_IMPACTED_CHANGED_LINES_UNCOVERED = "changed_lines_uncovered"


def _testmon_baseline_warm() -> bool:
    """True iff testmon has a baseline it will actually select against, i.e.
    it will NOT select-all.

    Existence AND size come from a SINGLE `stat()` inside a try/except so the
    file vanishing between a probe and a read (a concurrent
    `--seed-testmon`/`--impacted` run, another worktree, a mid-purge) cannot
    crash the gate. A vanished or unreadable baseline reads as cold, matching
    the module's tolerate-vanish concurrency model.

    **A `-wal`/`-shm` sidecar next to the primary reads as COLD.** Size alone is
    only a proxy for usability, and it is unsound in exactly the states that
    leave sidecars behind — verified against real testmon 2.2.0:

    - an INTERRUPTED run (Ctrl-C, OOM, laptop sleep) leaves `.testmondata` at
      4096 B with a populated `-wal`. `PRAGMA user_version` still reads 14, so
      `_ensure_testmon_db_safe` does not purge it, and its orphan-sidecar branch
      only fires when the primary is ABSENT. A non-`.py` change against that DB
      ran **40 passed** (select-all) where a cleanly seeded one ran `no tests`;
    - an IN-FLIGHT self-heal (`_rebuild_testmon_baseline` and the select-all
      that follows), whose window is minutes long on a 7 000-test suite.

    In both, treating the baseline as warm would let the non-`.py` early exit
    return 0 where the pre-exit gate ran the suite. One `exists()` pair closes
    both, and errs the safe way: a spurious cold reading only costs a full pass.

    KNOWN GAP — see issue #341. A package install/upgrade/removal, or a Python
    MICRO bump, resets testmon's environment fingerprint so it select-alls while
    the file looks perfectly warm (size > 0, `user_version` 14, no sidecars).
    That state is persistent rather than transient, because the exit never runs
    pytest and so never refreshes the fingerprint. Accepted for now: `--impacted`
    is the LOCAL pre-commit gate and CI runs the whole suite authoritatively, so
    the blast radius is a developer learning from CI rather than broken code
    reaching main.
    """
    try:
        if TESTMON_DATA.stat().st_size <= 0:
            return False
    except OSError:
        # FileNotFoundError (vanished baseline) plus any other transient stat
        # failure — treat all as cold.
        return False
    if any((TESTMON_DATA.parent / (TESTMON_DATA.name + suffix)).exists() for suffix in ("-wal", "-shm")):
        return False
    # QS-547 D12: the file also holds the harness's environment; only rows of
    # the product's make the product pass select against it.
    return _testmon_env_seeded(TESTMON_DATA, _PRODUCT_ENV)


def _run_impacted_pass(base: str) -> tuple[str, bool]:
    """Run ONE testmon-selected pass against `base`; return `(verdict, ran_select_all)`.

    Pipeline: reset accumulated coverage iff the baseline is absent (so the pass
    starts clean) → testmon-selected tests under `--cov` (writes coverage.xml) →
    diff-cover --fail-under=100 on the changed lines. Factored out of
    `check_impacted` (QS-283 A4) so the self-heal retry can re-run the SAME pass
    against the already-resolved base — no second `git fetch` / tooling probe.

    DB hygiene (`_ensure_testmon_db_safe`) is the CALLER's job, run once before
    the non-`.py` early exit. It used to live here, which meant a change set
    that took the exit never got its `.testmondata` checked at all — a corrupt
    baseline survived indefinitely while a developer on a doc-only stretch kept
    getting 0 back in milliseconds.

    `ran_select_all` reports whether THIS pass ran as a select-all: the
    `.testmondata` absence, so it is True both for a genuinely fresh baseline
    AND when the caller's hygiene just purged a corrupt/schema-mismatched DB.
    `check_impacted` uses it to suppress a pointless self-heal retry when the
    first pass already select-all'd. Returns one of the `_IMPACTED_*` verdicts
    paired with that flag.
    """
    # QS-278: a missing `.testmondata` here (first-ever run, or just purged by
    # the caller's hygiene as corrupt/schema-mismatched) means testmon is about to
    # select ALL tests — a fresh baseline. Reset the accumulated `--cov-append`
    # coverage data so it reflects only this clean full run, never stale lines
    # from an earlier branch state. When the DB exists, accumulation is
    # intentional. `ran_select_all` records this select-all decision for the
    # caller's self-heal gate: a baseline purged by hygiene means this pass IS
    # the clean select-all, so no retry can improve on it.
    # QS-547 D12: a file holding no product rows (only the harness's) select-alls
    # too. One that cannot be read, or has a non-empty `-wal`, keeps today's
    # reading: it exists, so no select-all.
    state = _read_testmon_state(TESTMON_DATA)
    ran_select_all = state.status == "missing" or (state.status == "ok" and _PRODUCT_ENV not in state.envs)
    if ran_select_all:
        _reset_coverage_data()
    # QS-276 review-fix SF1 (#05): delete any stale coverage.xml from a
    # previous run BEFORE the testmon/cov pass. Otherwise a pytest-cov
    # emission failure would be masked — the N7 exists-guard below would
    # see the *old* report and diff-cover would score the changed lines
    # against stale data instead of failing loudly.
    COVERAGE_XML.unlink(missing_ok=True)
    _emit("impacted", f"selecting impacted tests (testmon) vs base {base}")
    # QS-290 (S-5): spawn NO collect-only probe. testmon's selection size is
    # unknowable before the run, so the denominator is learned from the pass's
    # own `[N/M]` progress suffix instead.
    result = _stream_pytest(_build_testmon_cmd(), total_tests=_LEARN_FROM_STREAM)
    if not result["passed"]:
        # QS-569 review F-005: pytest's output first, as the extra tests and the harness
        # run print it: a run that writes no short summary (a conftest that cannot be
        # imported) has nothing else to say why.
        _emit_failed_run("impacted", result)
        _emit("impacted", "FAIL (selected tests failed)")
        return _IMPACTED_TESTS_FAILED, ran_select_all

    # QS-276 review-fix N7: pytest-cov writes coverage.xml even on a
    # zero-collection run (verified for the pinned version), but guard
    # defensively — if a future pytest-cov stops emitting it, diff-cover
    # would silently read a stale/missing file. Combined with the SF1
    # pre-delete above, a fresh report is guaranteed or we fail loudly.
    if not COVERAGE_XML.exists():
        _emit("impacted", f"FAIL (coverage report not written: {COVERAGE_XML})")
        return _IMPACTED_NO_COVERAGE_XML, ran_select_all

    # NH1: bound diff-cover so a hang can't break the sub-15s promise.
    dc = _run(_build_diff_cover_cmd(base), timeout=_DIFF_COVER_TIMEOUT_SECONDS)

    # QS-276 review-fix SF2 (#03) + NH2 (#04): a timed-out diff-cover
    # returns the synthetic 124 from `_run`. Report THAT as the primary
    # verdict FIRST — before writing dc.stdout (which is empty/partial on
    # timeout, NH2) and before the coverage messaging (which would
    # mislabel a timeout as "<100% covered", SF2).
    if dc.returncode == 124:
        _emit("impacted", f"FAIL (diff-cover timed out after {_DIFF_COVER_TIMEOUT_SECONDS}s)")
        sys.stderr.write(dc.stderr)
        sys.stderr.flush()
        return _IMPACTED_DIFF_COVER_TIMEOUT, ran_select_all

    sys.stdout.write(dc.stdout)
    sys.stdout.flush()
    if dc.returncode != 0:
        # SF-B (#04): the "baseline stale" branch was removed (diff-cover's
        # three-dot range means an advanced origin/<base> can't inflate the
        # changed-line set, so that scenario never occurs). A non-zero,
        # non-timeout diff-cover is a changed-line coverage gap — possibly a
        # testmon/coverage desync (self-heal-retriable) or a genuine gap.
        _emit("impacted", "FAIL (changed lines <100% covered)")
        _emit_reseed_guidance()
        sys.stderr.write(dc.stderr)
        sys.stderr.flush()
        return _IMPACTED_CHANGED_LINES_UNCOVERED, ran_select_all
    _emit("impacted", "PASS (changed lines 100% covered)")
    return _IMPACTED_PASS, ran_select_all


def check_impacted() -> int:
    """Run the `--impacted` pre-commit gate; return the process exit code.

    Pipeline: tooling probe → orphan-shard hygiene → testmon DB hygiene →
    lane check → cheap checks and doc drift → extra tests → non-`.py` early
    exit → diff-base ladder → one `_run_impacted_pass` → (on an incremental
    changed-line FAIL) exactly one self-heal rebuild + retry → harness run.
    Everything from the early exit on, up to the harness run, lives in
    `_check_impacted_tail`; its exit code is folded with the extra tests' and
    the harness run's verdict by `_with_side_checks`.

    **The side checks** cover what the change set can break and the testmon
    pass cannot see. They run BEFORE the early exit, so a change set with no
    `.py` file can still fail. The cheap checks and doc drift run no test:
    both run, and when either fails the run stops there (QS-569), on the last
    line `[impacted] FAIL (checks failed: <names>; tests not run)`, exit 1. The
    extra tests, the tail and the harness run do not stop one another.

    *Cheap checks* — the commands CI's lint and typecheck jobs run, and the
    translations check of its aggregate job, on a change set that can move
    their verdict (`_impacted_cheap_gate_names`, the canonical statement):

    - `ruff_format`, `ruff_lint` and `mypy`, always together, iff any path
      (a) is a `.py`/`.pyi`/`.ipynb` under `LINT_TARGETS` (the product and
      every factory Python file: `_in_lint_targets`), or (b) is the `__init__.py` or
      `__init__.pyi` directly in a top-level directory of `LINT_TARGETS`
      (`custom_components/`, `scripts/`, `tests/`), or (c) is exactly
      `pyproject.toml`, `requirements.txt` or `requirements_test.txt`, or (d)
      has a basename in
      `{pyproject.toml, ruff.toml, .ruff.toml, mypy.ini, .mypy.ini, setup.cfg}`
      at the repo root or anywhere under one of those top-level directories —
      such a file would OVERRIDE the root ruff config (none exists today), or
      (e) is a `.py`/`.pyi` at the repo root, which can shadow a script
      module that the scripts import by bare name.
    - `translations` iff any path is a generator input:
      `custom_components/quiet_solar/strings.json`, anything under
      `custom_components/quiet_solar/translations/`,
      `scripts/strings_from_homeassistant.json`,
      `scripts/generate_translations.py`, `scripts/generate-translations.sh`.
    - A `None` path listing (git failure) selects all four — fail-closed.

    *Doc drift* — `check_doc_drift.py` on the change set
    (`_impacted_doc_drift`).

    *Extra tests* — the test paths testmon cannot select
    (`_impacted_extra_test_paths`).

    Exit codes: 0 pass · 1 selected-test failure OR diff-coverage <100% OR a
    side check failed (a cheap check or doc drift before any test) OR
    lane-check failure · 3 testmon / diff-cover not
    importable. No resolvable diff base warns and skips the diff-coverage
    check (exit 0), so an offline dev isn't blocked.

    Fail-safe: a corrupt / schema-incompatible `.testmondata` makes
    testmon select *all* tests (its native recovery), never silently
    under-select.

    Self-heal: on an INCREMENTAL run (`was_incremental` — `.testmondata`
    present and non-empty, captured BEFORE any purge — AND the first pass
    did not itself select-all) that reports changed lines <100%, rebuild the
    testmon baseline (purge + coverage reset + shard clear) and re-run the
    SAME pass once as a clean select-all. A false FAIL (a covering test
    wrongly deselected) recovers to PASS; a genuine gap still exits 1. A
    select-all run skips the retry — its FAIL is already ground truth.
    """
    if not _impacted_tooling_available():
        _emit("impacted", "pytest-testmon / diff-cover not importable — install requirements_test.txt")
        return 3

    # Reap orphaned `.coverage.*` shards from a killed prior run before the
    # cov pass, so stale fragments can't `--cov-append` into this run's
    # coverage.xml. The combined `.coverage` survives (warm baseline). Done
    # here, above the early exit, so a non-`.py` run reaps them too.
    _clean_orphan_cov_shards()

    # Capture the incremental signal BEFORE any DB-purging hygiene step runs.
    # A non-empty `.testmondata` means testmon is about to INCREMENTALLY
    # select a subset — the only case where a changed-line FAIL might be a
    # testmon/coverage desync worth self-healing.
    was_incremental = _testmon_baseline_warm()

    # DB hygiene must run BEFORE the early exit, not inside `_run_impacted_pass`:
    # the exit returns without ever reaching that pass, so a corrupt
    # `.testmondata` would never be purged and a developer on a doc-only stretch
    # would keep getting 0 back in milliseconds while the DB stayed broken.
    _ensure_testmon_db_safe()

    # Before the early exit: a missing declaration fails, and a cross-target
    # diff warns, on a docs-only change set too.
    if _emit_lane_check(_check_lane_targets()):
        return 1

    paths = _change_set(untracked=True)
    # QS-569 D2: the checks that run no test come first, both of them, and a
    # failure ends the run there: its fix takes seconds, a new run follows anyway.
    cheap = [*_impacted_cheap_checks(paths), *_impacted_doc_drift(paths)]
    if cheap:
        _emit("impacted", f"FAIL (checks failed: {', '.join(cheap)}; tests not run)")
        return 1
    # QS-547 R11-18: the harness selection is computed once; a change set the
    # harness run does not take parses nothing.
    selection = _harness_selection(paths) if _harness_runs(paths) else None
    failed = [*_impacted_extra_tests(paths, selection)]
    rc = _check_impacted_tail(early_exit_paths=paths, was_incremental=was_incremental)
    # QS-547 D12: the harness run comes after the product tail, whatever it
    # returned, so that its testmon data never makes the product side skip the
    # coverage reset of a select-all run.
    failed += _impacted_harness(paths, selection)
    return _with_side_checks(rc, failed)


def _check_impacted_tail(*, early_exit_paths: list[str] | None, was_incremental: bool) -> int:
    """`check_impacted` after the lane and side checks.

    The warm-baseline non-`.py` early exit, the diff-base ladder, one
    `_run_impacted_pass` and the self-heal retry.
    """
    # A change set with no `.py` file at all makes the testmon pass
    # structurally vacuous — testmon fingerprints only `.py`, so it could
    # never select a test, and diff-cover has no Python lines to score. Exit
    # before the `git fetch`, the pytest spawn and the diff-cover spawn.
    # `None` means "unknown" (a git failure) and must fall through.
    #
    # GATED ON A WARM BASELINE, and the probe is re-read POST-hygiene. "testmon
    # could never select a test" holds only while `.testmondata` is usable:
    # against a cold one testmon select-alls, proven with real testmon —
    #
    #     COLD (no .testmondata), note.txt changed -> 1 passed     (select-all)
    #     WARM,                   note.txt changed -> no tests ran (0 selected)
    #
    # so on a cold baseline a doc-only change that breaks a doc-pinned guard
    # test must not return 0 here. The probe must be the POST-hygiene one — a
    # corrupt DB looks warm but has just been purged, after which testmon
    # select-alls too. Cold falls through to the full pass.
    if _testmon_baseline_warm():
        if early_exit_paths is not None and not any(p.endswith(".py") for p in early_exit_paths):
            _emit("impacted", "PASS (no Python files changed - no test to select, no line to cover)")
            return 0

    base = _resolve_diff_base()
    if base is None:
        _emit("impacted", "no diff base resolvable — skipping diff-coverage check (offline/fresh worktree)")
        return 0

    verdict, ran_select_all = _run_impacted_pass(base)
    if verdict == _IMPACTED_PASS:
        return 0
    # Self-heal only a genuine INCREMENTAL desync. Two conditions must hold:
    # the verdict is a changed-line miss, and the run was truly incremental —
    # the pre-hygiene baseline was warm (`was_incremental`) AND the first pass
    # did not itself select-all (`not ran_select_all`). A corrupt or
    # schema-mismatched `.testmondata` is warm pre-hygiene but gets purged,
    # after which the first pass select-alls; without the `ran_select_all`
    # guard a genuine gap there would fire a pointless rebuild + second full
    # select-all.
    if verdict == _IMPACTED_CHANGED_LINES_UNCOVERED and was_incremental and not ran_select_all:
        _emit(
            "impacted",
            "rebuilding testmon baseline and re-checking (changed lines <100% on an incremental run)",
        )
        _rebuild_testmon_baseline()
        retry_started = time.monotonic()
        retry_verdict, _ = _run_impacted_pass(base)
        _journal_self_heal(time.monotonic() - retry_started, retry_verdict)
        return 0 if retry_verdict == _IMPACTED_PASS else 1
    return 1


def _gate_journal() -> Path | None:
    """The gate's journal: one JSON object per line, under the common git directory.

    That directory is shared by every worktree of the repository and
    outlives them, and nothing in it is ever committed. None when git cannot
    name it.
    """
    res = _run(["git", "rev-parse", "--git-common-dir"], timeout=_FETCH_TIMEOUT_SECONDS)
    if res.returncode != 0 or not res.stdout.strip():
        return None
    return (REPO_ROOT / res.stdout.strip()).resolve() / "qs-gate-journal.jsonl"


def _journal_self_heal(seconds: float, verdict: str) -> None:
    """Record one self-heal: how long its second pass took, and what it found.

    The self-heal cannot tell a baseline that disagrees with the coverage
    data from a real coverage gap. A green second pass means the rebuild
    repaired something; a red one, that a whole-suite run was spent to give
    the same failure. The journal is there to count both. Writing it never
    fails the gate.
    """
    try:
        journal = _gate_journal()
        if journal is None:
            return
        entry = {
            "date": datetime.now(UTC).isoformat(timespec="seconds"),
            "event": "self-heal",
            "branch": _run(["git", "branch", "--show-current"], timeout=_FETCH_TIMEOUT_SECONDS).stdout.strip(),
            "seconds": round(seconds, 1),
            "verdict": verdict,
        }
        with open(journal, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    except OSError as exc:
        _emit("impacted", f"warning: the self-heal could not be journaled ({exc})")


# ---------------------------------------------------------------------------
# The testmon baseline: seeding it, adopting a copy
# ---------------------------------------------------------------------------
#
# `.testmondata` is replaced, never rebuilt in place. A seed builds the next
# baseline in `SEED_SIDE` and swaps it in once it is complete, so the previous
# baseline stays usable the whole time (a worktree created meanwhile copies
# it, and over-selects by one merge at worst) and a failed, killed or
# preempted seed changes nothing.


def _sidecars(db: Path) -> list[Path]:
    """The SQLite write-ahead log and shared-memory files of `db`."""
    return [db.with_name(db.name + suffix) for suffix in ("-wal", "-shm")]


def _remove_db(db: Path) -> None:
    """Delete a SQLite file and its sidecars."""
    for path in (db, *_sidecars(db)):
        path.unlink(missing_ok=True)


def _fold_wal(db: Path) -> None:
    """Write `db`'s write-ahead log into its main file: the file alone is then the whole database."""
    conn = sqlite3.connect(str(db))
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()


class _TestmonState(NamedTuple):
    """What a read-only look at a testmon file finds.

    `status` is `missing`, `unreadable` (not SQLite, not testmon's, or a
    non-empty `-wal`: the main file is not the whole database) or `ok`;
    `detail` says why it is unreadable; `envs` are the environments with
    recorded tests.
    """

    status: str
    detail: str = ""
    user_version: int | None = None
    envs: frozenset[str] = frozenset()


def _read_testmon_state(db: Path) -> _TestmonState:
    """Read `db` as it is: no lock, no sidecar created (`mode=ro&immutable=1`), the WAL ignored."""
    if not db.is_file():
        return _TestmonState("missing", f"{db} does not exist")
    wal = _sidecars(db)[0]
    try:
        if wal.stat().st_size > 0:
            return _TestmonState("unreadable", f"{wal.name} is not empty: a run was killed, or is still writing")
    except OSError:
        pass
    try:
        conn = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
        try:
            stored = int(conn.execute("PRAGMA user_version").fetchone()[0])
            rows = conn.execute(
                "SELECT DISTINCT e.environment_name FROM test_execution t JOIN environment e ON t.environment_id = e.id"
            ).fetchall()
        finally:
            conn.close()
    except (sqlite3.Error, TypeError, ValueError) as exc:
        return _TestmonState("unreadable", f"{db.name} is not a readable testmon database ({exc})")
    return _TestmonState("ok", user_version=stored, envs=frozenset(str(row[0]) for row in rows))


def _testmon_env_seeded(db: Path, env: str) -> bool:
    """True when `db` is readable and records tests in the testmon environment `env` (QS-547)."""
    state = _read_testmon_state(db)
    return state.status == "ok" and env in state.envs


def _baseline_problem(db: Path) -> str | None:
    """Why `db` cannot serve as a testmon baseline, or None when it can.

    A usable baseline is a readable SQLite file with the schema the installed
    testmon expects and recorded tests in the product's environment,
    `default`; the harness's, `harness`, is optional (QS-547 D14). Its main
    file is the whole database: a write-ahead log with content means a run
    was killed, or is still writing. The file is read as it is, without a
    lock and without creating a sidecar beside it.
    """
    state = _read_testmon_state(db)
    if state.status != "ok":
        return state.detail
    expected = _testmon_schema_version()
    if expected is None:
        return "testmon is not importable, so the schema it expects is unknown"
    if state.user_version != expected:
        return f"{db.name} has schema version {state.user_version}, testmon expects {expected}"
    if _PRODUCT_ENV not in state.envs:
        return f"{db.name} records no test in the environment {_PRODUCT_ENV}"
    return None


def _install_baseline(new: Path) -> None:
    """Make `new` the baseline. `.testmondata` exists at every instant: the swap is one rename.

    The old baseline's sidecars go first, so that SQLite never replays the old
    write-ahead log over the new file. The accumulated coverage data belonged
    to the old baseline's runs and goes too.
    """
    for sidecar in _sidecars(TESTMON_DATA):
        sidecar.unlink(missing_ok=True)
    os.replace(new, TESTMON_DATA)
    for sidecar in _sidecars(new):
        sidecar.unlink(missing_ok=True)
    _reset_coverage_data()


def _write_seed_status(state: str, **fields: object) -> None:
    """Write the `SEED_STATUS` marker atomically (temp sibling + `os.replace`).

    Best-effort: a write failure is reported on stderr and never stops the
    seed.
    """
    tmp = SEED_STATUS.with_suffix(SEED_STATUS.suffix + ".tmp")
    try:
        tmp.write_text(json.dumps({"state": state, **fields}), encoding="utf-8")
        os.replace(tmp, SEED_STATUS)
    except Exception as exc:  # noqa: BLE001 — the marker must never stop the seed
        _emit("seed-testmon", f"warning: could not write status marker ({state}): {exc}")
    finally:
        tmp.unlink(missing_ok=True)


def _pid_alive(pid: int) -> bool:
    """True when `pid` is a live process.

    `os.kill(pid, 0)` sends no signal: `ProcessLookupError` means the pid is
    gone, `PermissionError` that it exists under another user. The pid comes
    from the marker file, so any value `os.kill` rejects (out of range, not
    an int) reads as dead instead of raising.
    """
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except ProcessLookupError, OverflowError, ValueError, TypeError:
        return False
    return True


def _read_seed_marker(path: Path | None = None) -> dict | None:
    """The seed marker at `path` (`SEED_STATUS`, read at call time, by default), or None when it is
    missing, unreadable or not a JSON object."""
    try:
        marker = json.loads((path or SEED_STATUS).read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    if not isinstance(marker, dict):
        return None
    return marker


def _seed_lock_path() -> Path:
    """The advisory-lock file beside `SEED_STATUS`, derived at call time so that a test repointing the marker moves the lock too."""
    return SEED_STATUS.with_suffix(SEED_STATUS.suffix + ".lock")


# How long `_seed_lock` waits for the lock. Its holders keep it for the time
# of a claim, a copy or a swap: well under this.
_SEED_LOCK_WAIT_S = 30.0


@contextlib.contextmanager
def _seed_lock() -> Iterator[bool]:
    """An advisory lock (`fcntl.flock`) around what touches the marker and the baseline.

    A seed that ends, a seed that starts and a copy are serialized by it: a
    starting seed must not clear the side file while the ending one swaps it
    in. Yields True when the lock was acquired, False when it stayed held for
    `_SEED_LOCK_WAIT_S` or its file cannot be opened: the caller then goes on
    without preempting or replacing anything.
    """
    lock_fh = None
    acquired = False
    try:
        lock_fh = open(_seed_lock_path(), "a", encoding="utf-8")  # noqa: SIM115 — released in finally
    except OSError:
        lock_fh = None
    if lock_fh is not None:
        deadline = time.monotonic() + _SEED_LOCK_WAIT_S
        while not acquired:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except OSError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.1)
    try:
        yield acquired
    finally:
        if lock_fh is not None:
            if acquired:
                try:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
            lock_fh.close()


def _detach_session() -> int | None:
    """Move this process into its own session and process group; return the group id.

    Only for `--detached`: a seed run by hand keeps its terminal's job
    control. `os.setsid()` fails when the process already leads a group,
    which is as good. The group id lets a later seed kill this one together
    with its xdist workers; None when this process leads no group, in which
    case only the process itself can be killed.
    """
    try:
        os.setsid()
    except OSError:
        pass
    if os.getpgrp() == os.getpid():
        return os.getpgrp()
    return None


def _terminate_process_group(pgid: int | None, pid: int) -> None:
    """SIGTERM a preempted seed: its whole process group when it recorded one, else its pid.

    Best-effort: a target that is gone, foreign or out of range is ignored.
    """
    target = f"pgid {pgid}" if pgid is not None else f"pid {pid}"
    _emit("seed-testmon", f"preempting previous baseline refresh ({target})")
    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
    except ProcessLookupError, PermissionError, OverflowError, ValueError, TypeError, OSError:
        pass


def _find_running_predecessor(my_token: str) -> tuple[int, int | None] | None:
    """`(pid, pgid)` of another seed still running here, or None.

    It qualifies when the marker is `running`, carries a token other than
    `my_token`, and its `pid` is a live positive int. `pgid` is None when the
    marker recorded none. Call it under `_seed_lock()`.
    """
    marker = _read_seed_marker()
    if marker is None:
        return None
    if marker.get("state") != _SEED_STATE_RUNNING or marker.get("token") == my_token:
        return None
    pid = marker.get("pid")
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    if not _pid_alive(pid):
        return None
    pgid = marker.get("pgid")
    if not (isinstance(pgid, int) and not isinstance(pgid, bool) and pgid > 0):
        pgid = None
    return pid, pgid


def _running_fields(token: str, pid: int, pgid: int | None, started: float) -> dict:
    """The fields of a `running` marker; `pgid` only when there is one."""
    fields: dict = {"token": token, "pid": pid, "started": started}
    if pgid is not None:
        fields["pgid"] = pgid
    return fields


def _claim_and_preempt(token: str, pid: int, pgid: int | None, started: float) -> None:
    """Under the seed lock: claim the marker, then kill the seed that held it.

    Two seeds writing the same side baseline would corrupt it, so the last
    one wins. The lock is held across the kill, so each new seed sees exactly
    the one before it; the claim is written before the kill, so the marker
    never names a dead seed. Without the lock the marker is claimed and
    nothing is killed.
    """
    with _seed_lock() as locked:
        if not locked:
            _emit("seed-testmon", "seed lock busy — skipping preemption (best-effort claim)")
            _write_seed_status(_SEED_STATE_RUNNING, **_running_fields(token, pid, pgid, started))
            return
        predecessor = _find_running_predecessor(token)
        _write_seed_status(_SEED_STATE_RUNNING, **_running_fields(token, pid, pgid, started))
        if predecessor is not None:
            pred_pid, pred_pgid = predecessor
            _terminate_process_group(pred_pgid, pred_pid)


def _harness_seed_path() -> Path:
    """The copy of `SEED_SIDE` the seed's harness run writes into, derived at call time (QS-547)."""
    return SEED_SIDE.with_name(SEED_SIDE.name + ".harness")


def _finish_seed(token: str, problem: str | None, install: Path | None = None, **fields: object) -> bool:
    """End the seed `token`: swap `install` in, or nothing; write the completion marker.

    `install` is the file to install (the harness copy, or `SEED_SIDE`), or
    None when nothing is; `problem` is why there is no baseline, or None.
    The marker's `finished` is stamped here, after the swap.
    Under the seed lock, and only while the marker still carries `token`: a
    seed that was preempted touches nothing, since the marker and the side
    files belong to the seed that replaced it. Whichever of `SEED_SIDE` and
    the harness copy is not installed is removed. Returns True when the
    baseline was replaced.
    """
    with _seed_lock() as locked:
        marker = _read_seed_marker()
        if marker is None or marker.get("token") != token:
            return False
        if problem is None and install is None:
            problem = "nothing to install"
        if problem is None and not locked:
            problem = "the seed lock is held"
        if problem is None and install is not None:
            try:
                if install.is_file():
                    _fold_wal(install)
                problem = _baseline_problem(install)
                if problem is None:
                    _install_baseline(install)
            except (OSError, sqlite3.Error) as exc:
                problem = f"the new baseline could not be installed: {exc}"
        for side in (SEED_SIDE, _harness_seed_path()):
            if problem is not None or side != install:
                _remove_db(side)
        # `finished`: after the harness run and the swap (QS-547, review F-017).
        finished = time.time()
        if problem is None:
            _write_seed_status(_SEED_STATE_OK, token=token, **fields, finished=finished)
            return True
        _write_seed_status(_SEED_STATE_INCOMPLETE, token=token, problem=problem, **fields, finished=finished)
        return False


def _seed_owned(token: str) -> bool:
    marker = _read_seed_marker()
    return marker is not None and marker.get("token") == token


def _seed_harness(token: str) -> tuple[int | None, str | None]:
    """The seed's harness step: `harness` rows into a copy of `SEED_SIDE`; `(pytest code, problem)`.

    The caller has folded and checked `SEED_SIDE`. Under the seed lock, and
    while the marker carries `token`, the copy is made; the harness run
    happens outside the lock, under the token; then, under the lock again,
    the copy's WAL is folded and the copy checked. The code is None when the
    run did not happen (the token is gone, or the lock held); the problem is
    None when the copy is usable. A copy with no `harness` rows after an exit
    0 or 1 is a problem. An exit 2 or more leaves the copy out, with no
    problem: the caller installs the product file.
    """
    copy = _harness_seed_path()
    with _seed_lock() as locked:
        if not _seed_owned(token):
            return None, None
        if not locked:
            return None, "the seed lock is held"
        try:
            _remove_db(copy)
            shutil.copyfile(SEED_SIDE, copy)
        except OSError as exc:
            return None, f"the harness copy failed: {exc}"
    _emit("seed-testmon", f"adding the harness tests' data in {copy.name} (pytest --testmon --testmon-env=harness)")
    count = _collect_test_count([str(REPO_ROOT / _HARNESS_TESTS)], _HARNESS_CONFCUTDIR)
    result = _stream_pytest(
        _harness_testmon_cmd(select=True),
        total_tests=count if count is not None else _LEARN_FROM_STREAM,
        env={"TESTMON_DATAFILE": copy.name},
    )
    # QS-569 review F-003: the failing ids the closing hint tells to rerun.
    for ln in result.get("failed_ids", []):
        _emit("seed-testmon", ln)
    rc = result.get("returncode", 0)
    if rc >= 2 or rc < 0:  # a crash, a collection error, or a kill by a signal (review F-001)
        return rc, None
    with _seed_lock() as locked:
        if not _seed_owned(token):
            return rc, None
        if not locked:
            return rc, "the seed lock is held"
        try:
            if copy.is_file():
                _fold_wal(copy)
            problem = _baseline_problem(copy)
            if problem is None and not _testmon_env_seeded(copy, _HARNESS_ENV):
                problem = f"{copy.name} records no test in the environment {_HARNESS_ENV}"
        except (OSError, sqlite3.Error) as exc:
            problem = f"the harness copy could not be read: {exc}"
    return rc, problem


def seed_testmon(detached: bool = False) -> int:
    """Build a fresh testmon baseline and swap it in; no coverage, no verdict.

    The product's tests run under `pytest --testmon`, env `default`, writing
    `SEED_SIDE`; then the harness's (`tests/qs`, env `harness`) into a copy
    of it (`_seed_harness`, QS-547). `.testmondata` is replaced only when the
    product run left a usable baseline: with the copy when the harness run
    gave one too, else with the product file. A failing test still gives a
    baseline (pytest exit 1); a collection error or a crash (exit 2 and above)
    does not, and the previous baseline stays.

    testmon is pointed at the side file by `TESTMON_DATAFILE`, set to the
    file's name and not to its absolute path. testmon resolves it against
    pytest's root directory, and the tests that run a nested `pytest
    --testmon` in a scratch directory inherit the variable: a name sends
    their data to their own directory, an absolute path would send it into
    the baseline being built.

    A seed claims the marker and kills a seed still running here (`detached`
    puts this one in its own process group, so that the next can do the
    same). The lock is held for the claim, the fold and copy, and the swap;
    the two pytest runs happen outside it, under the marker's token.

    Returns 0 when the baseline was replaced, 1 when it was left as it was,
    3 when testmon is not importable, 4 when it was replaced but the harness
    run was red (its tests failed, it crashed, or its data was unusable).
    """
    token = uuid.uuid4().hex
    if not _testmon_available():
        _emit("seed-testmon", "pytest-testmon not importable — skipping")
        _write_seed_status(_SEED_STATE_SKIPPED, token=token, reason="pytest-testmon not importable")
        return 3
    pgid = _detach_session() if detached else None
    started = time.time()
    _claim_and_preempt(token, os.getpid(), pgid, started)
    _remove_db(SEED_SIDE)  # what a killed seed left behind
    _remove_db(_harness_seed_path())
    _emit("seed-testmon", f"building the next baseline in {SEED_SIDE.name} (pytest --testmon)")
    result = _stream_pytest(_build_seed_testmon_cmd(), env={"TESTMON_DATAFILE": SEED_SIDE.name})
    rc = result.get("returncode", 0)
    harness_rc: int | None = None
    harness_problem: str | None = None
    install: Path | None = None
    problem = f"pytest exited {rc} (collection error or crash)" if rc >= 2 else None
    if problem is None:
        with _seed_lock() as locked:
            if not _seed_owned(token):
                _emit("seed-testmon", f"{TESTMON_DATA.name} left as it was: another seed took over")
                return 1
            if not locked:
                problem = "the seed lock is held"
            else:
                try:
                    if SEED_SIDE.is_file():
                        _fold_wal(SEED_SIDE)
                    problem = _baseline_problem(SEED_SIDE)
                except (OSError, sqlite3.Error) as exc:
                    problem = f"the new baseline could not be read: {exc}"
    if problem is None:
        harness_rc, harness_problem = _seed_harness(token)
        usable = harness_rc is not None and 0 <= harness_rc < 2 and harness_problem is None
        install = _harness_seed_path() if usable else SEED_SIDE
    fields: dict[str, object] = {"started": started, "returncode": rc}
    if problem is None:
        fields["harness_returncode"] = harness_rc
        if harness_problem is not None:
            fields["harness_problem"] = harness_problem
    replaced = _finish_seed(token, problem, install, **fields)
    if not replaced:
        marker = _read_seed_marker() or {}
        why = marker.get("problem") if marker.get("token") == token else "another seed took over"
        _emit("seed-testmon", f"{TESTMON_DATA.name} left as it was: {why}")
        return 1
    _emit("seed-testmon", f"{TESTMON_DATA.name} replaced")
    if harness_rc == 0 and harness_problem is None:
        return 0
    if harness_problem is not None:
        _emit("seed-testmon", f"harness: FAIL ({harness_problem})")
    else:
        _emit("seed-testmon", f"harness: FAIL (exit {harness_rc})")
    # Review F-011: the hint names failing tests to rerun; a run that did not end on its own has none.
    if harness_rc is not None and harness_rc >= 1:
        _emit("seed-testmon", _HARNESS_HINT)
    return 4


def _build_seed_testmon_cmd() -> list[str]:
    """The seed's product pytest argv: the whole suite but `tests/qs` under `--testmon`, in parallel when xdist is there.

    Unlike `_build_testmon_cmd` it does not ignore
    `tests/test_quality_gate.py`: the baseline covers every test, or a later
    change to the gate would select them all.
    """
    cmd = [VENV_PYTHON, "-m", "pytest", "--testmon", _HARNESS_IGNORE, "-q"]
    workers = _pytest_workers()
    if workers is not None:
        cmd.extend(["-n", workers])
    return cmd


def adopt_testmon(source: Path) -> int:
    """Replace this checkout's baseline with a copy of `source` (`--adopt-testmon`).

    finish-task runs it on main after a merge that left main's tree identical
    to the task branch's: the worktree's baseline then describes main, and the
    copy replaces a seed. testmon selects on content checksums, so a copied
    baseline can select too many tests, never too few.

    Returns 0 when the baseline was replaced; 1, the previous baseline
    untouched, when `source` is not a usable baseline, or when a seed is
    running here (its result would replace the copy).
    """
    problem = _baseline_problem(source)
    if problem is None:
        with _seed_lock() as locked:
            if not locked:
                problem = "the seed lock is held"
            elif _find_running_predecessor("") is not None:
                problem = "a seed is running here"
            else:
                copy = SEED_SIDE.with_name(SEED_SIDE.name + ".copy")
                try:
                    shutil.copyfile(source, copy)
                    problem = _baseline_problem(copy)
                    if problem is None:
                        _install_baseline(copy)
                except OSError as exc:
                    problem = f"the copy failed: {exc}"
                finally:
                    _remove_db(copy)
    if problem is None:
        _emit("adopt-testmon", f"{TESTMON_DATA.name} replaced by a copy of {source}")
        return 0
    _emit("adopt-testmon", f"{TESTMON_DATA.name} left as it was: {problem}")
    return 1


# ---------------------------------------------------------------------------
# The dumb path: the CI jobs (`--ci <job>`) and the no-argument full run
# ---------------------------------------------------------------------------
#
# Fixed commands in a fixed order; each prints straight to the terminal and
# keeps its own exit code. Nothing here reads the change set to decide what
# to run, and there is no cache, no early exit and no testmon: a shortcut
# that goes wrong must not be able to turn CI green. The matrix, the
# artifact transfers and the permissions stay in the workflow file.

# How many shards CI splits the suite into. The workflow's matrix lists the
# same shards; a test keeps the two in step.
CI_SPLITS = 4

CI_JOBS = ("lint", "typecheck", "shard", "harness", "aggregate", "doc-drift")


def _step(name: str, cmd: list[str], env: dict[str, str] | None = None) -> int:
    """Run one command of the dumb path from the repo root; return its exit code."""
    print(f"[{name}] $ {shlex.join(cmd)}", flush=True)
    try:
        rc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=False).returncode
    except FileNotFoundError as exc:
        print(f"[{name}] {exc}", flush=True)
        rc = 127
    print(f"[{name}] {'PASS' if rc == 0 else f'FAIL (exit {rc})'}", flush=True)
    return rc


def _suite_env(**extra: str) -> dict[str, str]:
    """The environment of a dumb-path pytest run: the timezone the suite assumes, coverage's fast core."""
    return {**os.environ, "TZ": "Europe/Paris", "COVERAGE_CORE": "sysmon", **extra}


def ci_lint() -> int:
    """Ruff lint and format check, on the product and on every factory Python file."""
    lint = _step("ruff_lint", _ruff_cmd("check"))
    fmt = _step("ruff_format", _ruff_cmd("format", "--check"))
    return lint or fmt


def ci_typecheck() -> int:
    """mypy, on the product and on every factory Python file."""
    return _step("mypy", _mypy_cmd())


def ci_translations() -> int:
    """`translations/en.json` is what the generator produces from `strings.json`."""
    result = check_translations()
    if result["passed"]:
        return 0
    for field in ("detail", "stderr"):
        if result.get(field):
            print(f"[translations] {result[field]}", flush=True)
    return 1


def _record_collected_total(artifacts: Path) -> int:
    """Write how many tests pytest collects to `total-collected.txt`.

    The aggregate job reconciles the shards' executed tests against it, so
    a shard that silently drops tests is caught.
    """
    cmd = [VENV_PYTHON, "-m", "pytest", "tests/", _HARNESS_IGNORE, "--collect-only", "-q"]
    print(f"[collect] $ {shlex.join(cmd)}", flush=True)
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=_suite_env(),
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        print(proc.stdout + proc.stderr, flush=True)
        print(f"[collect] FAIL (exit {proc.returncode})", flush=True)
        return proc.returncode
    for line in proc.stdout.splitlines():
        match = _COLLECTED_RE.match(line.strip())
        if match:
            # `S/N tests collected (D deselected)`: S is what will run.
            total = match.group(1) or match.group(2)
            (artifacts / "total-collected.txt").write_text(f"{total}\n", encoding="utf-8")
            print(f"[collect] {total} tests collected", flush=True)
            return 0
    print("\n".join(proc.stdout.splitlines()[-20:]), flush=True)
    print("[collect] FAIL (no collection summary in pytest's output)", flush=True)
    return 1


def ci_shard(shard: int, artifacts: Path) -> int:
    """Run one shard of the suite under coverage, with a JUnit report.

    Leaves `.coverage.shard-<n>` and `junit-shard-<n>.xml` in `artifacts`;
    shard 1 also records the collected total. A shard's own coverage report
    shows only what that shard exercised: the verdict is the aggregate job's.

    The coverage data file is named relative to the repo root, where pytest
    runs, and moved to `artifacts` afterwards. Some tests run a nested
    `pytest --cov` in a scratch directory and inherit `COVERAGE_FILE`: a
    relative name sends their data to their own directory, an absolute one
    would make them erase the shard's.
    """
    artifacts.mkdir(parents=True, exist_ok=True)
    if shard == 1:
        collected = _record_collected_total(artifacts)
        if collected:
            return collected
    data_file = f".coverage.shard-{shard}"
    cmd = [
        VENV_PYTHON,
        "-m",
        "pytest",
        "tests/",
        _HARNESS_IGNORE,
        "-n",
        "auto",
        "--splits",
        str(CI_SPLITS),
        "--group",
        str(shard),
        f"--cov={PRODUCT_PACKAGE.rstrip('/')}",
        f"--junitxml={artifacts / f'junit-shard-{shard}.xml'}",
    ]
    rc = _step(f"shard {shard}/{CI_SPLITS}", cmd, _suite_env(COVERAGE_FILE=data_file))
    if artifacts != REPO_ROOT:
        for produced in REPO_ROOT.glob(f"{data_file}*"):
            shutil.move(produced, artifacts / produced.name)
    return rc


def ci_aggregate(artifacts: Path) -> int:
    """The verdict over the shards: translations, shard reconciliation, 100% combined coverage.

    The combined data file is written in `artifacts`, so a local run leaves
    the repo's own `.coverage` alone. Combining consumes the shards' data
    files: the job runs once per set of shards.
    """
    env = {**os.environ, "COVERAGE_FILE": str(artifacts / ".coverage")}
    translations = ci_translations()
    reconcile = _step(
        "reconcile",
        [VENV_PYTHON, str(SCRIPT_DIR / "ci_reconcile_shards.py"), str(artifacts), "--splits", str(CI_SPLITS)],
    )
    coverage = _step("coverage combine", [VENV_PYTHON, "-m", "coverage", "combine", str(artifacts)], env)
    if coverage == 0:
        coverage = _step(
            "coverage report",
            [VENV_PYTHON, "-m", "coverage", "report", "--show-missing", "--fail-under=100"],
            env,
        )
    return translations or reconcile or coverage


def ci_doc_drift(branch: str | None) -> int:
    """The doc-drift check on the branch's committed change set.

    The change set is this check's input, not a way to skip it; when git
    cannot give it the job fails.
    """
    paths = _change_set(untracked=False)
    if paths is None:
        print("[doc-drift] FAIL (the change set could not be computed: git failure)", flush=True)
        return 1
    return _step("doc-drift", _doc_drift_cmd(paths, branch))


def ci_harness() -> int:
    """The harness tests, all of `tests/qs`, in their own pytest run (QS-547).

    No coverage: the product's coverage is the shards'. A failure prints the
    hint: rerun the failing ones through `--quick`, debug one by its node id.
    """
    rc = _step("harness", _harness_cmd([_HARNESS_TESTS], "-n", "auto"), _suite_env())
    if rc:
        print(f"[harness] {_HARNESS_HINT}", flush=True)
    return rc


def full_suite() -> int:
    """The whole product suite in one pytest run, at 100% coverage; the harness tests are `ci_harness`'s."""
    cmd = [
        VENV_PYTHON,
        "-m",
        "pytest",
        "tests/",
        _HARNESS_IGNORE,
        "-n",
        "auto",
        f"--cov={PRODUCT_PACKAGE.rstrip('/')}",
        "--cov-report=term-missing",
        "--cov-fail-under=100",
    ]
    return _step("tests", cmd, _suite_env())


def full_run() -> int:
    """The no-argument run: everything CI checks on the tree, in one process.

    Every check runs whatever the earlier ones said. The exit code is the
    first failing check's.
    """
    checks: list[tuple[str, Callable[[], int]]] = [
        ("lint", ci_lint),
        ("typecheck", ci_typecheck),
        ("translations", ci_translations),
        ("tests", full_suite),
        ("harness", ci_harness),
    ]
    codes = [(name, check()) for name, check in checks]
    failed = [name for name, rc in codes if rc]
    print()
    print(f"FAILED gates: {', '.join(failed)}" if failed else "All quality gates passed.")
    return next((rc for _, rc in codes if rc), 0)


def run_ci_job(job: str, *, shard: int | None, artifacts: Path, branch: str | None) -> int:
    """Dispatch `--ci <job>`."""
    if job == "lint":
        return ci_lint()
    if job == "typecheck":
        return ci_typecheck()
    if job == "shard":
        assert shard is not None
        return ci_shard(shard, artifacts)
    if job == "harness":
        return ci_harness()
    if job == "aggregate":
        return ci_aggregate(artifacts)
    return ci_doc_drift(branch)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="The quality gate. With no argument: everything CI checks on the tree, in one process."
    )
    parser.add_argument(
        "--quick",
        nargs="+",
        metavar="PATH",
        help=(
            "Fast iteration mode: run only the cited test paths (files, "
            "directories or node ids) with sysmon; skip ruff/mypy/"
            "translations/coverage. xdist only above a small-run threshold."
        ),
    )
    parser.add_argument(
        "--impacted",
        action="store_true",
        help=(
            "Pre-commit gate: testmon-selected tests under --cov, diff-cover "
            "--fail-under=100 on the changed lines, and the checks the change "
            "set calls for (ruff, mypy, translations, doc drift, harness tests)."
        ),
    )
    parser.add_argument(
        "--ci",
        choices=CI_JOBS,
        default=None,
        metavar="JOB",
        help=f"Run one CI job: {', '.join(CI_JOBS)}.",
    )
    parser.add_argument(
        "--shard",
        type=int,
        default=None,
        metavar="N",
        help=f"Which shard to run, 1 to {CI_SPLITS}. Required by, and only valid with, --ci shard.",
    )
    parser.add_argument(
        "--artifacts",
        default=None,
        metavar="DIR",
        help=(
            "Where --ci shard writes its coverage data, JUnit report and test "
            "count, and where --ci aggregate reads them. Default: the repo root."
        ),
    )
    parser.add_argument(
        "--lane-check",
        action="store_true",
        help=(
            "Run only the lane check (declaration + cross-target "
            "classification) — no pytest, no coverage. CI passes --branch "
            "alongside it."
        ),
    )
    parser.add_argument(
        "--branch",
        default=None,
        metavar="BRANCH",
        help=(
            "The task branch, for --lane-check and --ci doc-drift in CI, where "
            "a pull_request checkout is a detached merge ref (pass "
            '"${{ github.head_ref }}").'
        ),
    )
    parser.add_argument(
        "--seed-testmon",
        action="store_true",
        help=(
            "Build a new .testmondata via `pytest --testmon` (no coverage, no verdict) "
            "beside the current one, and replace it when the run succeeds."
        ),
    )
    parser.add_argument(
        "--detached",
        action="store_true",
        help=(
            "Run --seed-testmon in its own session and process group, so that a later "
            "seed can stop the whole pytest tree. finish-task passes it; omit it for "
            "a run by hand. Only valid with --seed-testmon."
        ),
    )
    parser.add_argument(
        "--adopt-testmon",
        default=None,
        metavar="PATH",
        help=(
            "Replace .testmondata with a copy of the baseline at PATH, when that one "
            "is usable and no seed is running here."
        ),
    )
    args = parser.parse_args()

    # --impacted is a self-contained inner-loop gate with its own selection
    # + coverage semantics, incompatible with --quick's bare-pytest run.
    if args.impacted and args.quick:
        parser.error("you cannot combine --impacted with --quick")

    # --lane-check is a self-contained read-only subcommand, incompatible
    # with every other execution mode (including the baseline subcommands).
    if args.lane_check and (args.impacted or args.quick):
        parser.error("you cannot combine --lane-check with --impacted or --quick")
    if args.lane_check and (args.seed_testmon or args.adopt_testmon):
        parser.error("you cannot combine --lane-check with --seed-testmon or --adopt-testmon")
    # --ci runs one fixed job; it combines with no other mode.
    if args.ci and (args.impacted or args.quick or args.lane_check or args.seed_testmon or args.adopt_testmon):
        parser.error("you cannot combine --ci with another mode")
    if args.ci == "shard":
        if args.shard is None or not 1 <= args.shard <= CI_SPLITS:
            parser.error(f"--ci shard requires --shard N, 1 to {CI_SPLITS}")
    elif args.shard is not None:
        parser.error("--shard is only valid with --ci shard")
    if args.artifacts is not None and args.ci not in ("shard", "aggregate"):
        parser.error("--artifacts is only valid with --ci shard or --ci aggregate")
    # --branch names the task branch on CI's detached checkout; anywhere
    # else it is a usage error.
    if args.branch is not None and not (args.lane_check or args.ci == "doc-drift"):
        parser.error("--branch is only valid with --lane-check or --ci doc-drift")

    # The baseline subcommands are not gate modes: combined with one, or with
    # each other, main()'s dispatch order would silently drop one of the two.
    if args.seed_testmon and args.adopt_testmon:
        parser.error("you cannot combine --seed-testmon with --adopt-testmon")
    for flag, given in (("--seed-testmon", args.seed_testmon), ("--adopt-testmon", args.adopt_testmon)):
        if given and (args.impacted or args.quick):
            parser.error(f"you cannot combine {flag} with --impacted or --quick")
    if args.detached and not args.seed_testmon:
        parser.error("--detached is only valid with --seed-testmon")

    # `--quick ""` would otherwise resolve to REPO_ROOT and silently collect
    # the whole suite. Reject before any path resolution.
    if args.quick and any(not p for p in args.quick):
        parser.error("--quick paths must be non-empty")

    # `REPO_ROOT / "/etc/passwd"` discards REPO_ROOT (pathlib semantics) and
    # `..` escapes the worktree. Both would silently run pytest outside the
    # repo. Resolve each path and confirm it sits under REPO_ROOT.
    if args.quick:
        for raw in args.quick:
            resolved = (REPO_ROOT / raw).resolve()
            try:
                resolved.relative_to(REPO_ROOT)
            except ValueError:
                parser.error(f"--quick path must be inside the repo: {raw}")

    if args.quick:
        # Don't promise xdist we won't deliver: `_pytest_workers()` returns None
        # exactly when xdist is absent or explicitly disabled, in which case the
        # threshold is irrelevant and the run is serial regardless of size.
        mode = "single-process" if _pytest_workers() is None else f"xdist above {_SERIAL_MAX_TESTS} tests"
        sys.stderr.write(
            f"[quick] running {len(args.quick)} path(s) with sysmon, {mode}"
            f" (no coverage / ruff / mypy / translations)\n"
        )
        sys.stderr.flush()
        result = check_pytest_files(args.quick)
        result["name"] = f"pytest --quick ({len(args.quick)} path(s))"
        _output_results([result], all_passed=result["passed"])
        sys.exit(0 if result["passed"] else 1)

    if args.lane_check:
        sys.exit(run_lane_check(args.branch))

    if args.impacted:
        sys.exit(check_impacted())

    if args.seed_testmon:
        sys.exit(seed_testmon(detached=args.detached))

    if args.adopt_testmon:
        sys.exit(adopt_testmon(Path(args.adopt_testmon)))

    if args.ci:
        artifacts = Path(args.artifacts).resolve() if args.artifacts else REPO_ROOT
        sys.exit(run_ci_job(args.ci, shard=args.shard, artifacts=artifacts, branch=args.branch))

    sys.exit(full_run())


if __name__ == "__main__":
    main()

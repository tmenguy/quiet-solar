#!/usr/bin/env python3
"""The quality gate: the one place tests, lint, type checks and coverage are run.

Usage:
    python scripts/qs/quality_gate.py --impacted
    python scripts/qs/quality_gate.py --quick PATH [PATH ...]
    python scripts/qs/quality_gate.py
    python scripts/qs/quality_gate.py --ci JOB [--shard N] [--artifacts DIR] [--branch B]
    python scripts/qs/quality_gate.py --lane-check [--branch B]
    python scripts/qs/quality_gate.py --seed-testmon [--detached --seed-token T]
    python scripts/qs/quality_gate.py --seed-testmon-follow --seed-token T

Modes:
    --impacted               The local pre-commit gate. Runs the tests testmon
                             selects for the change set, requires 100% coverage
                             of the changed lines (diff-cover), and runs what the
                             change set can break and testmon cannot see: ruff,
                             mypy and translations, the doc-drift check, and the
                             harness tests when a harness file changed.
    --quick PATH [PATH ...]  The cited test paths only, no coverage. For
                             iterating on a test.
    (no argument)            Everything CI checks on the tree, in one process:
                             lint, type check, translations, the whole suite at
                             100% coverage. No shortcut of any kind.
    --ci JOB                 One job of `.github/workflows/pr-quality.yml`:
                             lint, typecheck, shard (with --shard N), aggregate,
                             doc-drift. --artifacts DIR is where a shard writes
                             its coverage data, JUnit report and test count, and
                             where aggregate reads them (default: the repo root).
    --lane-check             The lane declaration of the task's issue against
                             the change set. --branch names the task branch on a
                             detached checkout (CI).
    --seed-testmon           Rebuild .testmondata with `pytest --testmon` (no
                             coverage, no verdict). finish-task runs it on main
                             with --detached and --seed-token T.
    --seed-testmon-follow    Read-only: stream the detached seed run's progress
                             until it ends. Requires --seed-token T.

`--ci` and the no-argument run are a dumb path: fixed commands in a fixed
order, each with its own output and exit code. They never look at the change
set to decide what to run, use no cache and no testmon, so a shortcut that
goes wrong locally cannot turn CI green.

Exit codes:
    0 = pass
    1 = a check failed (the dumb path exits with the failing command's code)
    2 = argument error
    3 = --impacted: testmon / diff-cover not importable
    --seed-testmon-follow reuses 1, 3, 4 and 5 with its own meanings (see
    `seed_testmon_follow`).
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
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
from typing import Any, NamedTuple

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

# What the lint and type checks cover, relative to the repo root. Ruff covers
# the harness scripts too; mypy and the coverage requirement stop at the product.
PRODUCT_PACKAGE = "custom_components/quiet_solar/"
HARNESS_SCRIPTS = "scripts/qs/"
LINT_TARGETS = (PRODUCT_PACKAGE, HARNESS_SCRIPTS)


def _venv_tool(name: str) -> str:
    """Return the absolute path to a tool inside the venv."""
    return str(VENV_BIN / name)


def _ruff_cmd(*args: str) -> list[str]:
    """A ruff command over `LINT_TARGETS`: the one CI runs and the one `--impacted` runs."""
    return [VENV_PYTHON, "-m", "ruff", *args, *LINT_TARGETS]


def _mypy_cmd() -> list[str]:
    """The mypy command, shared by CI and `--impacted`."""
    return [VENV_PYTHON, "-m", "mypy", PRODUCT_PACKAGE]


def _run(
    cmd: list[str], cwd: str | None = None, timeout: float | None = None
) -> subprocess.CompletedProcess[str]:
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
        sys.stderr.write(
            f"[pytest] {count} tests <= {_SERIAL_MAX_TESTS} - single-process "
            f"(skipping xdist spin-up)\n"
        )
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


def _collect_test_count(targets: list[str]) -> int | None:
    """Return the number of tests `pytest --collect-only -q` finds under `targets`.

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
    count_cmd = [VENV_PYTHON, "-m", "pytest", "--collect-only", "-q", *targets]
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
) -> dict:
    """Run pytest with real-time progress reporting.

    Prints a progress line every ~10% of tests. Returns a result dict
    (`name`, `passed`, `returncode`, `coverage`, `missing`, `detail`,
    `stderr`). The main subprocess runs with `COVERAGE_CORE=sysmon` for
    faster coverage tracking.

    `total_tests` — ONE parameter, three modes:

    - `None` → collect the denominator here, against the whole `TESTS_DIR`
      tree. That is the seed path's (`seed_testmon`) semantics: it really
      does run everything.
    - `_LEARN_FROM_STREAM` → unknown; read it off the run's own `[N/M]`
      progress suffix (S-5). `_run_impacted_pass` uses this because testmon's
      selection size is unknowable up front, and `check_pytest_files` uses it
      when its collect probe came back unknown.
    - any other `int` → the caller already knows the count; spawn NOTHING extra
      and treat it as authoritative. `check_pytest_files` passes the count it
      needed anyway for its worker decision. A genuine `0` is authoritative
      too — a stray `[N/M]` must not redefine it.

    It replaced the old `collect_targets` parameter: with both present,
    forwarding an unknown (`None`) count re-triggered a whole-tree collect
    and spawned a third subprocess.

    Both subprocess invocations explicitly pass `encoding="utf-8"` and
    `errors="replace"` so decoding pytest output never crashes under
    `LANG=C` / `LC_ALL=POSIX` (S5). The default `text=True` would fall
    back to the system locale and raise `UnicodeDecodeError` mid-stream
    on non-ASCII content (Unicode ellipses, curly quotes in parametrize
    ids, non-ASCII assertion messages).
    """
    learn_from_stream = total_tests == _LEARN_FROM_STREAM
    if learn_from_stream:
        total_tests = 0
    elif total_tests is None:
        total_tests = _collect_test_count([str(TESTS_DIR)]) or 0

    milestone_every = max(1, total_tests // 10) if total_tests > 0 else 50

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        cwd=str(REPO_ROOT),
        env=_pytest_env(),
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

        # QS-290 (S-5): learn the denominator from the run's OWN output. Under
        # `-o console_output_style=count` every progress line carries a
        # `[current/total]` suffix whose total is the SELECTED count — exactly
        # what a testmon pass cannot know up front, and previously the reason a
        # whole-tree `--collect-only` subprocess was spawned to produce a
        # denominator that was also WRONG for this path (it printed
        # `done (0/6912)` for a 0-selected run). Only fill a denominator the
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
    # S2: include skipped/xfailed/xpassed in the total so suites with xfail
    # markers don't appear short. Suppress zero-count labels for readability.
    # Emitted UNCONDITIONALLY. The previous
    # `total_tests > 0 or final_total > 0` guard silently dropped this line on a
    # 0-test run — which is the single most common inner-loop invocation, a `.py`
    # edit testmon deselects to 0 tests — leaving nothing at all between
    # `selecting impacted tests (testmon)…` and the verdict. The old
    # `done (0/6912)` had the wrong denominator but did confirm the pass ran;
    # `done (0/0)` is both honest and present.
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
        # QS-276 review-fix NH4 (#03): expose the raw pytest exit code so
        # callers (e.g. seed_testmon) can distinguish a mere test failure
        # (1, DB still updated) from a collection error / internal crash
        # (>=2, .testmondata may be partial).
        "returncode": proc.returncode,
        "coverage": coverage,
        "missing": missing_lines[:10],
        "detail": stdout_text[-500:] if not passed else "",
        "stderr": stderr_text[-300:] if not passed else "",
    }


def check_pytest_files(test_files: list[str]) -> dict:
    """Run pytest on specific test paths (files or directories), no coverage.

    Serves `--quick` and the extra tests of `--impacted`.

    Serial fast path: xdist's spin-up (one whole-target collection per
    worker, each re-importing the HA-heavy conftest) costs several seconds
    regardless of how few tests run. Measured on a 43-test target: serial
    11.5 s vs xdist 16.8 s (pytest phase). So a target at or below
    `_SERIAL_MAX_TESTS` runs single-process, and says so. One
    `--collect-only` probe (`_collect_test_count`) serves BOTH that decision
    and the progress denominator. A missing xdist falls back to serial
    silently.
    """
    if not test_files:
        return {"name": "pytest (no test files changed)", "passed": True, "detail": ""}

    abs_files = [str(REPO_ROOT / f) for f in test_files]
    # Narrow the collect-only probe to the cited paths so we don't walk the
    # whole `tests/` tree just to count one file's tests (review-fix #01
    # finding 2).
    count = _collect_test_count(abs_files)
    workers = _resolve_files_workers(count)
    # `-o console_output_style=count` matches the impacted pass. It is what makes
    # the unknown-count path (`_LEARN_FROM_STREAM` below) able to learn a
    # denominator at all: under the default style pytest prints `[NN%]`, the
    # `[N/M]` shape never appears, and mid-run progress silently vanishes.
    cmd = [VENV_PYTHON, "-m", "pytest", *abs_files, "-q", "-o", "console_output_style=count"]
    if workers is not None:
        cmd.extend(["-n", workers])
    # An unknown count (`None`) must NOT be forwarded: `_stream_pytest` would
    # read it as "collect the whole tree yourself" and spawn a second probe. It
    # maps to the explicit learn-from-the-stream sentinel rather than to `0`,
    # which is a real (authoritative) count.
    return _stream_pytest(cmd, total_tests=count if count is not None else _LEARN_FROM_STREAM)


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
    "mypy": f"rerun: venv/bin/python -m mypy {PRODUCT_PACKAGE}",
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
        # both.
        if not r["passed"]:
            for field in ("detail", "stderr"):
                reason = r.get(field)
                if reason:
                    for line in reason.split("\n")[:5]:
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
# QS-286: sidecar completion marker for the detached `--seed-testmon` run.
# REPO_ROOT is `__file__`-relative (cwd- and symlink-resolved), so the marker
# always lands beside the main worktree's `.testmondata` regardless of the
# detached process's cwd — a later `--seed-testmon-status` query from
# $MAIN_DIR reads the same file.
SEED_STATUS = REPO_ROOT / ".testmondata.seed-status"
# QS-299: the shared seed log the detached `--seed-testmon` run redirects its
# stdout/stderr to (previously only a shell redirect target; now a first-class
# constant the follower reads to synthesize its progress line). Anchored under
# REPO_ROOT for the same cwd-independent relocation invariant as SEED_STATUS.
SEED_LOG = REPO_ROOT / ".testmondata.seed.log"
# QS-299 review-fix #02 (finding #6): named constants for the seed marker's
# `state` field, shared by every producer (`seed_testmon`) and consumer
# (`seed_testmon_status`, `seed_testmon_follow`, `_find_running_predecessor`) so
# a typo can't silently fall through to "unreadable" and the states have one
# definition.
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
# vs origin/main but not re-exercised this run would read as uncovered and
# diff-cover would FAIL spuriously. Accumulation keeps prior coverage so the
# changed-line verdict stays correct while the run stays fast. The data is
# reset only on a fresh select-all baseline (see `_reset_coverage_data`).
COVERAGE_DATA = REPO_ROOT / ".coverage"

# QS-276 review-fix S1: cap the inner-loop `git fetch origin main` so a
# dead/slow remote degrades to a stale base + warning instead of hanging
# the gate. CI re-fetches authoritatively, so a short bound is safe.
_FETCH_TIMEOUT_SECONDS = 15.0

# QS-290 (S-7): skip the `--impacted` `git fetch origin main` when the
# per-worktree `FETCH_HEAD` marker shows `origin/main` was fetched more
# recently than this. Repeat inner-loop runs within a TDD burst re-fetch the
# same ref for nothing.
#
# Safe by construction: a stale base is OLDER, so diff-cover's changed-line
# set is a SUPERSET — a TTL hit can turn a PASS into a FAIL, never a FAIL into
# a PASS. (Not turned into a test: that is a property of git's merge-base
# semantics, so any such test would assert the mock.) After a force-push of
# main the stale ref may not be an ancestor at all, but the window is 10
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
        "import importlib.util as u, sys; "
        "sys.exit(0 if u.find_spec('testmon') and u.find_spec('diff_cover') else 1)"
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
# `not-for-merge` flag. Verified against real git for `git fetch origin main`,
# `git fetch origin <other>`, `git fetch upstream main`, and a bare
# `git fetch origin` (which lists main plus `not-for-merge` siblings). Kept in
# sync with the branch `_fetch_origin_main` actually fetches.
_FETCH_HEAD_MAIN_FIELD = "branch 'main' of "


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


def _fetch_head_records_origin_main(marker: Path) -> bool:
    """True iff `FETCH_HEAD` records a fetch that brought **origin's** `main` down.

    `FETCH_HEAD` records the last fetch of *anything*. `gh pr checkout <n>`
    (fetches `refs/pull/N/head`), `git fetch origin <other-branch>`, an editor
    plugin fetching tags — each rewrites the marker without advancing
    `origin/main`. A fresh mtime alone therefore cannot support the claim the
    skip line makes, and the "staleness is bounded at 10 minutes" argument
    justifying the whole TTL would not hold.

    The REMOTE matters too, not just the branch name: matching only the
    `branch 'main' of ` prefix accepted any remote's main. Verified in a
    two-remote clone — after `git fetch upstream main` the marker reads
    `branch 'main' of …/upstream` while `origin/main`, the ref the base ladder
    actually resolves, was never fetched and may be arbitrarily stale. That is
    the standard fork workflow (`origin` = fork, `upstream` = canonical). The URL
    is already in the field being parsed, so checking it costs one cheap
    `git remote get-url`.

    `main` flagged `not-for-merge` still counts — the ref came down, which is all
    the TTL needs. Any probe failure, unreadable marker, or absent `origin`
    returns False, i.e. "fetch as usual".

    (Keying the TTL on `refs/remotes/origin/main`'s mtime instead was rejected on
    measurement: after a clone that ref is PACKED, so the loose path does not
    exist at all, and even when loose git does not rewrite it when a fetch finds
    no new commits. A quiet main is the common case, so that marker would make
    the TTL never hit and delete the feature's entire benefit.)
    """
    remote = _run(["git", "remote", "get-url", "origin"])
    if remote.returncode != 0:
        return False
    origin_url = _normalize_remote_url(remote.stdout)
    if not origin_url:
        return False
    try:
        content = marker.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    for line in content.splitlines():
        field = line.split("\t")[-1].strip()
        if not field.startswith(_FETCH_HEAD_MAIN_FIELD):
            continue
        if _normalize_remote_url(field[len(_FETCH_HEAD_MAIN_FIELD) :]) == origin_url:
            return True
    return False


def _fetch_head_age() -> float | None:
    """Age in seconds since `origin/main` was last fetched, or None if unknown.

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
    - a marker that records a fetch of something other than **origin's** `main`
      (see `_fetch_head_records_origin_main`);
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
    if not _fetch_head_records_origin_main(marker):
        return None
    age = time.time() - stat.st_mtime
    if age < 0:
        return None
    return age


def _fmt_fetch_age(age: float) -> str:
    """Render the since-last-fetch age compactly for the skip line: `12s` / `3m`."""
    return f"{int(age)}s" if age < 60 else f"{int(age // 60)}m"


def _fetch_origin_main() -> None:
    """Best-effort `git fetch origin main`, warning on failure.

    Ignore failure — an offline dev still resolves a local `main` or the
    upstream merge-base. QS-276 review-fix S1: bound the fetch so a hung/slow
    remote can't block the sub-15s inner loop, and WARN on a non-zero result so
    a silently-failed fetch (offline / timeout) — which leaves a stale
    `origin/main` whose changed-line set may diverge from CI's — is observable
    instead of pretending the base was fetched fresh.
    """
    fetch = _run(["git", "fetch", "origin", "main"], timeout=_FETCH_TIMEOUT_SECONDS)
    if fetch.returncode != 0:
        _emit(
            "impacted",
            "warning: `git fetch origin main` failed/timed out — diff base may be stale vs CI",
        )


def _resolve_diff_base() -> str | None:
    """Resolve the `--impacted` diff base: fetch `origin/main`, then walk the ladder.

    `origin/main` is fetched first so the local changed-line set matches
    CI's. Returns the resolved ref / sha, or None when nothing resolves
    (offline / fresh worktree with no upstream); the caller then warns and
    skips the diff-coverage check. The base is live git, independent of the
    seeded `.testmondata`.

    The fetch is TTL-cached on when `origin/main` was last fetched. If the
    base then fails to resolve, the fetch is retried ONCE — a skipped fetch
    must never be the reason we give up.
    """
    age = _fetch_head_age()
    if age is not None and age < _FETCH_TTL_SECONDS:
        skipped_fetch = True
        _emit("impacted", f"diff base: fetch skipped (origin/main fetched {_fmt_fetch_age(age)} ago)")
    else:
        skipped_fetch = False
        _fetch_origin_main()
    base = _resolve_base_ladder()
    if base is None and skipped_fetch:
        _fetch_origin_main()
        # The first walk already emitted any shallow-clone warning;
        # repeating it for the same invocation is noise.
        base = _resolve_base_ladder(warn=False)
    if base is not None:
        # Name the chosen base so an unexpected diff-cover range is debuggable.
        _emit("impacted", f"diff base: {base}")
    return base


def _resolve_base_ladder(warn: bool = True) -> str | None:
    """Walk `origin/main` → `main` → upstream merge-base; no fetching.

    The one base ladder: the diff-coverage base (`_resolve_diff_base`) and
    the change set (`_change_set`) both come from it.

    A candidate ref is only accepted if it shares a merge-base with HEAD: a
    shallow clone can resolve `origin/main` to a commit with no common
    ancestor, which would diff against unrelated history. `warn=False`
    silences the warning about such a ref.
    """
    for ref in ("origin/main", "main"):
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
    """Every path this branch changes against its merge-base with main, or None when git cannot say.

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

    Scoping every rung to the merge-base (rather than to main's tip) keeps
    main's own commits since the fork out of the set.

    The merge-base is computed before `_resolve_diff_base`'s fetch, so it
    can differ from the one diff-cover uses later. An advance of
    `origin/main` only shrinks the post-fetch changed set; a force-push of
    `main` can grow it, which is rare and bounded.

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

# Basenames that, if ADDED at the repo root or under `custom_components/`, would
# OVERRIDE the root ruff/mypy config and so can flip the CI verdict (QS-371 S2).
# None exist today; the trigger fires the moment one is added.
_CHEAP_TOOL_CONFIG_BASENAMES = frozenset(
    {"pyproject.toml", "ruff.toml", ".ruff.toml", "mypy.ini", ".mypy.ini", "setup.cfg"}
)


def _path_moves_tool_verdict(p: str) -> bool:
    """True iff path `p` can change the ruff/mypy verdict on the package (S2)."""
    # (a) any `.py` / `.pyi` under the package (a stub overrides its module).
    if p.startswith(_CHEAP_PACKAGE_PREFIX) and (p.endswith(".py") or p.endswith(".pyi")):
        return True
    # (b) the package's parent __init__ / its stub (import-path shape).
    if p in {"custom_components/__init__.py", "custom_components/__init__.pyi"}:
        return True
    # (c) the repo-root dependency / config files (exact paths).
    if p in _CHEAP_TOOL_CONFIG_PATHS:
        return True
    # (d) a config basename that would override the root config, added at the
    # repo root (no `/`) or anywhere under `custom_components/`. Ruff/mypy pick
    # the closest config walking up from the target, so a config anywhere in
    # `custom_components/` (not just the package dir) can flip CI's verdict.
    basename = p.rsplit("/", 1)[-1]
    if basename in _CHEAP_TOOL_CONFIG_BASENAMES and ("/" not in p or p.startswith(_CHEAP_COMPONENTS_PREFIX)):
        return True
    return False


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
_CHEAP_PACKAGE_PREFIX = "custom_components/quiet_solar/"
# The `custom_components/` tree (broader than the package dir): an override
# ruff/mypy config anywhere under it — not just the package dir — flips CI's
# verdict, because the tools walk up from the target to the closest config.
_CHEAP_COMPONENTS_PREFIX = "custom_components/"


def _impacted_cheap_gate_names(paths: list[str] | None) -> list[str]:
    """The cheap gates a change set can move, in `_CHEAP_GATE_ORDER`.

    Pure — no I/O. The trigger rules are documented in `check_impacted`'s
    docstring. `None` (the path listing failed) selects every gate: fail-closed.
    """
    if paths is None:
        return list(_CHEAP_GATE_ORDER)
    tools = any(_path_moves_tool_verdict(p) for p in paths)
    harness = any(p.startswith(HARNESS_SCRIPTS) and p.endswith(".py") for p in paths)
    translations = any(
        p in _CHEAP_TRANSLATIONS_PATHS or p.startswith(_CHEAP_TRANSLATIONS_PREFIX) for p in paths
    )
    names: list[str] = []
    if tools or harness:
        names.extend(("ruff_format", "ruff_lint"))
    if tools:
        names.append("mypy")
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
        "tests/test_quality_gate.py",
    }
)
_HARNESS_TESTS = "tests/qs"
_GATE_TESTS = "tests/test_quality_gate.py"
_UI_ASSETS_PREFIX = "custom_components/quiet_solar/ui/"
_UI_ASSETS_TESTS = "tests/test_dashboard_rendering.py"


def _impacted_extra_test_paths(paths: list[str] | None) -> list[str]:
    """The test paths `--impacted` runs outright, because testmon cannot select them.

    testmon fingerprints `.py` files only, so a test that reads another kind
    of file is never selected when that file changes:

    - a non-Python harness file (agent templates, `.claude/`, `.github/`,
      `docs/workflow/`, shell scripts, root config: whatever `targets`
      classifies as factory) or a doc under `docs/agents/` → `tests/qs`,
      which reads them all;
    - a dashboard template or card resource under `ui/` →
      `tests/test_dashboard_rendering.py`.

    And one file the testmon pass ignores by path: a change to the gate's
    own sources → `tests/test_quality_gate.py`.

    `None` (unknown change set) selects everything: fail-closed.
    """
    if paths is None:
        return [_HARNESS_TESTS, _GATE_TESTS, _UI_ASSETS_TESTS]
    non_py = [p for p in paths if not p.endswith(".py")]
    extra: list[str] = []
    if any(targets.classify(p) == "factory" or p.startswith("docs/agents/") for p in non_py):
        extra.append(_HARNESS_TESTS)
    if any(p in _GATE_SOURCES for p in paths):
        extra.append(_GATE_TESTS)
    if any(p.startswith(_UI_ASSETS_PREFIX) for p in non_py):
        extra.append(_UI_ASSETS_TESTS)
    return extra


def _impacted_extra_tests(paths: list[str] | None) -> list[str]:
    """Run the extra test paths, no coverage; return `["extra_tests"]` when they fail."""
    extra = _impacted_extra_test_paths(paths)
    if not extra:
        return []
    _emit("extra-tests", f"running {' '.join(extra)} (changed files testmon cannot follow)")
    result = check_pytest_files(extra)
    if result["passed"]:
        _emit("extra-tests", "PASS")
        return []
    for text in (result.get("detail", ""), result.get("stderr", "")):
        for ln in text.splitlines():
            _emit("extra-tests", ln)
    _emit("extra-tests", f"rerun: python scripts/qs/quality_gate.py --quick {' '.join(extra)}")
    _emit("extra-tests", "FAIL")
    return ["extra_tests"]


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
    """Resolve `(issue, branch)` from `QS_<N>`, or None (→ check skipped).

    CI fallback (review N-1, found independently by three reviewers): a
    `pull_request` checkout is a detached merge ref where
    `git branch --show-current` is empty, which would silently no-op the
    check in CI. When it yields nothing AND `_is_ci()`, fall back to the
    `--branch` value the workflow step passes (`${{ github.head_ref }}` —
    the PR's source branch on every `pull_request` event). Locally the
    override is ignored: not a task branch means nothing to enforce.
    """
    result = _run(["git", "branch", "--show-current"])
    branch = result.stdout.strip() if result.returncode == 0 else ""
    if not branch and _is_ci() and branch_override:
        branch = branch_override.strip()
    # Pure digits only (review-fix #01): `int()` accepts underscore
    # digit-grouping, so `QS_332_2` (a plausible "second attempt" branch)
    # parsed as issue #3322 and the gate enforced the WRONG issue's
    # declaration. `isdigit()` also rejects the empty suffix.
    if not branch.startswith("QS_") or not branch[3:].isdigit():
        return None
    return int(branch[3:]), branch


def _read_lane_label_cache(issue: int, branch: str) -> list[str] | None:
    if _is_ci():
        return None
    try:
        data = json.loads(LANE_CACHE_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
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
    never be re-failed by a stale cache.
    """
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
    except (json.JSONDecodeError, TypeError, KeyError, AttributeError):
        # `AttributeError` (QS-332 review-fix #04): a non-dict top-level
        # value (`null`, `[]`, `42`) makes `.get` raise, which used to
        # escape this guard as a raw traceback.
        return None
    ok, _missing, _message = targets.validate_declaration(labels)
    if ok and not _is_ci():
        try:
            LANE_CACHE_FILE.write_text(
                json.dumps(
                    {"issue": issue, "branch": branch, "labels": labels, "time": time.time()}
                ),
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

    Skipped (all-None result) when no `QS_<N>` issue is resolvable —
    checked FIRST, so a non-task branch pays no git calls. The change
    set is tracked files only (`_change_set`); a git failure — `None` —
    gets exactly the `gh`-failure treatment: local warn + skip, CI fail
    closed.
    """
    resolved = _resolve_lane_issue(branch_override)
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
            f"(QS-332: every task is born in exactly one lane).\n"
            + message.replace("<N>", str(issue))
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
            "\npath, is the classifier). If the "
            + opposite
            + "-side portion is substantial,"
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
    except (TypeError, ValueError):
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
        # `0 tests` (the QS_281 dead end). Unlink the orphans so the next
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
    state appears "covered" now ("partial coverage appears" in the QS_281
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
    """Purge `.testmondata` (+WAL/SHM) AND clear accumulated coverage so the
    next `pytest --testmon` pass is a clean from-scratch select-all.

    QS-283: the shared rebuild used by BOTH `seed_testmon` (A3) and the
    `check_impacted` self-heal retry (A4). Spelling the rebuild — purge +
    coverage reset + shard clear — once guarantees the two callers can never
    diverge. `_reset_coverage_data()` already unlinks the combined `.coverage`
    AND globs/unlinks its `.coverage.*` shards, so after this helper the next
    select-all run `--cov-append`s onto an empty store: no orphan shard can
    re-fold in, and a stale baseline cannot survive to under-select.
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
        f"--cov={SRC_DIR}",
        # QS-278: accumulate coverage across inner-loop runs. testmon
        # reselects 0 tests for a no-op re-run and only an edit's subset for
        # an incremental change; `--cov-append` keeps the prior runs'
        # coverage so the diff-cover changed-line verdict (vs origin/main)
        # stays correct without re-running the whole impacted set every
        # time. The data is reset on a fresh select-all baseline so it can't
        # grow stale across unrelated branch states.
        "--cov-append",
        "--cov-report=",
        f"--cov-report=xml:{COVERAGE_XML}",
        "-q",
        # QS-290 (S-5): print `[current/total]` instead of `[NN%]` so
        # `_stream_pytest` can read the SELECTED-test denominator off the run
        # itself. This replaced a whole-tree `--collect-only` subprocess that
        # cost ~30% of the whole zero-work gate AND produced the wrong number
        # for this path (`done (0/6912)` — the tree, not the selection).
        "-o",
        "console_output_style=count",
    ]
    workers = _pytest_workers()
    if workers is not None:
        cmd.extend(["-n", workers])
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
        _venv_tool("diff-cover"),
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
    (`merge-base(base, HEAD)...HEAD`), so an advanced `origin/main` does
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
    - an IN-FLIGHT `--seed-testmon` / `_rebuild_testmon_baseline`, whose window
      is minutes long on a 7 000-test suite.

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
    return not any(
        (TESTMON_DATA.parent / (TESTMON_DATA.name + suffix)).exists()
        for suffix in ("-wal", "-shm")
    )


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
    ran_select_all = not TESTMON_DATA.exists()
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
        # three-dot range means an advanced origin/main can't inflate the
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
    lane check → the side checks (cheap checks, doc drift, extra tests) →
    non-`.py` early exit → diff-base ladder → one `_run_impacted_pass` → (on
    an incremental changed-line FAIL) exactly one self-heal rebuild + retry.
    Everything from the early exit on lives in `_check_impacted_tail`; its
    exit code is folded with the side checks' verdict by `_with_side_checks`.

    **The side checks** cover what the change set can break and the testmon
    pass cannot see. None of them short-circuits: the tail still runs, so one
    run surfaces every problem. They run BEFORE the early exit, so a change
    set with no `.py` file can still fail.

    *Cheap checks* — the commands CI's lint and typecheck jobs run, and the
    translations check of its aggregate job, on a change set that can move
    their verdict (`_impacted_cheap_gate_names`, the canonical statement):

    - `ruff_format`, `ruff_lint` and `mypy` iff any path (a) is a
      `.py`/`.pyi` under `custom_components/quiet_solar/`, or (b) is
      `custom_components/__init__.py` or `custom_components/__init__.pyi`, or
      (c) is exactly `pyproject.toml`, `requirements.txt` or
      `requirements_test.txt`, or (d) has a basename in
      `{pyproject.toml, ruff.toml, .ruff.toml, mypy.ini, .mypy.ini, setup.cfg}`
      at the repo root or anywhere under `custom_components/` — such a file
      would OVERRIDE the root ruff/mypy config (none exists today).
    - `ruff_format` and `ruff_lint` also iff any path is a `.py` under
      `scripts/qs/`. Ruff always covers both the package and `scripts/qs/`;
      mypy covers the package only.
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
    side check failed OR lane-check failure · 3 testmon / diff-cover not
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
    failed = [*_impacted_cheap_checks(paths), *_impacted_doc_drift(paths), *_impacted_extra_tests(paths)]
    rc = _check_impacted_tail(early_exit_paths=paths, was_incremental=was_incremental)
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
    if (
        verdict == _IMPACTED_CHANGED_LINES_UNCOVERED
        and was_incremental
        and not ran_select_all
    ):
        _emit(
            "impacted",
            "rebuilding testmon baseline and re-checking (changed lines <100% on an incremental run)",
        )
        _rebuild_testmon_baseline()
        retry_verdict, _ = _run_impacted_pass(base)
        return 0 if retry_verdict == _IMPACTED_PASS else 1
    return 1


def _write_seed_status(state: str, **fields: object) -> None:
    """Write the `SEED_STATUS` marker atomically (temp sibling + os.replace),
    best-effort (swallow any error so a write failure never aborts the
    detached rebuild), cleaning up the temp file in a `finally`. No `fsync`.
    """
    tmp = SEED_STATUS.with_suffix(SEED_STATUS.suffix + ".tmp")
    try:
        tmp.write_text(json.dumps({"state": state, **fields}), encoding="utf-8")
        os.replace(tmp, SEED_STATUS)
    except Exception as exc:  # noqa: BLE001 — courtesy marker; never abort the rebuild
        # Best-effort still emits one diagnostic line so a marker that never
        # appears is traceable (review-fix #02) — contract unchanged: no raise.
        _emit("seed-testmon", f"warning: could not write status marker ({state}): {exc}")
    finally:
        tmp.unlink(missing_ok=True)


def _pid_alive(pid: int) -> bool:
    """Return True if `pid` is a live process (QS-286).

    `os.kill(pid, 0)` sends no signal but validates the target:
    `ProcessLookupError` → the pid is gone (dead); `PermissionError` → the
    pid exists but is owned by another user (alive-but-not-ours → alive);
    success → alive. Extracted as a patchable seam so the status reader's
    `running` branches are coverable without spawning real processes.

    Total by design (review-fix #04): the pid comes from an untrusted marker,
    so an out-of-`pid_t`-range value (`10**19` → `OverflowError`) or any other
    bad input (`ValueError`/`TypeError`) is treated as dead rather than
    escaping and crashing the read-only status query. An out-of-range pid is
    unambiguously not a live process, so "dead" (→ interrupted, exit 1) is the
    correct verdict.
    """
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except (ProcessLookupError, OverflowError, ValueError, TypeError):
        return False
    return True


def _read_seed_marker() -> dict | None:
    """Parse the `SEED_STATUS` marker; return the dict, or None when it is
    missing / unreadable / not a JSON object (QS-299).

    A single tolerant reader shared by the follower, the preemptor, and
    `seed_testmon_status` (which previously parsed the marker inline). Callers
    that need to tell "missing" apart from "unreadable" (e.g.
    `seed_testmon_status`'s two distinct messages) re-check `SEED_STATUS.exists()`
    themselves — this helper deliberately collapses both to None.
    """
    try:
        marker = json.loads(SEED_STATUS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(marker, dict):
        return None
    return marker


def _seed_lock_path() -> Path:
    """Sidecar advisory-lock file beside `SEED_STATUS` (QS-299).

    Derived from `SEED_STATUS` at call time (not a frozen module constant) so a
    test that repoints `SEED_STATUS` to a tmp path gets a matching lock path,
    mirroring `_write_seed_status`'s temp-sibling convention.
    """
    return SEED_STATUS.with_suffix(SEED_STATUS.suffix + ".lock")


@contextlib.contextmanager
def _seed_lock() -> Iterator[bool]:
    """Best-effort OS advisory lock (`fcntl.flock`, non-blocking) serializing the
    seed marker read→claim→kill critical section (QS-299).

    Yields True when the exclusive lock was acquired, False otherwise (lock busy,
    or the lock file could not even be opened). A False yield tells the caller to
    degrade to an unlocked best-effort claim WITHOUT preemption — never to race —
    so a contended lock can only cost a duplicate seed (safe), never the C2
    TOCTOU. The yield sits in a plain try/finally (no `except` around it) so an
    exception raised inside the `with` body propagates cleanly and the lock is
    still released.
    """
    lock_fh = None
    acquired = False
    try:
        lock_fh = open(_seed_lock_path(), "a", encoding="utf-8")  # noqa: SIM115 — released in finally
    except OSError:
        lock_fh = None
    if lock_fh is not None:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except OSError:
            acquired = False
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
    """Detach the current process into its own session/process group (QS-299).

    Called ONLY when `--detached` is passed (finish-task's `nohup` launch); a
    hand-run foreground `--seed-testmon` skips this so Ctrl-C / job control keep
    working. `os.setsid()` may raise `EPERM` when we are *already* a group leader
    (common in the `( … & )` subshell). Either way we then record `pgid` iff we
    genuinely lead our own group (`os.getpgrp() == os.getpid()`) — covering both
    the setsid-success and the setsid-`EPERM`-already-leader branches — so a
    later preemptor can `killpg` the whole tree (controller + xdist workers).
    Returns None when we are not a group leader, in which case preemption falls
    back to a single-pid kill (rare, harmless: orphaned workers exit on their own).
    """
    try:
        os.setsid()
    except OSError:
        # EPERM: already a session/group leader — harmless, we may still lead
        # our own group (checked below).
        pass
    if os.getpgrp() == os.getpid():
        return os.getpgrp()
    return None


def _terminate_process_group(pgid: int | None, pid: int) -> None:
    """Best-effort SIGTERM a preempted predecessor seed (QS-299).

    `os.killpg(pgid, SIGTERM)` when a `pgid` was recorded (kills the controller
    AND its xdist workers), else a single-pid `os.kill(pid, SIGTERM)`. Fully
    best-effort: a dead / foreign / out-of-`pid_t`-range target never raises out
    of here (mirrors `_pid_alive`'s totality). Emits one diagnostic line.
    """
    target = f"pgid {pgid}" if pgid is not None else f"pid {pid}"
    _emit("seed-testmon", f"preempting previous baseline refresh ({target})")
    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OverflowError, ValueError, TypeError, OSError):
        # Dead / foreign / out-of-range — nothing to preempt; stay best-effort.
        pass


def _find_running_predecessor(my_token: str) -> tuple[int, int | None] | None:
    """Return `(pid, pgid)` of a live predecessor seed to preempt, or None (QS-299).

    A predecessor qualifies only when the current marker is `running`, carries a
    DIFFERENT token, and its `pid` is a live positive int. `pgid` is returned
    when the marker recorded one (its own process group), else None (single-pid
    kill fallback). Must be called under `_seed_lock()`.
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
    """Assemble the `running` marker fields, including `pgid` only when set (QS-299)."""
    fields: dict = {"token": token, "pid": pid, "started": started}
    if pgid is not None:
        fields["pgid"] = pgid
    return fields


def _claim_and_preempt(token: str, pid: int, pgid: int | None, started: float) -> None:
    """Under the seed lock: read the predecessor, CLAIM the marker (before the
    kill), then SIGTERM the predecessor — all inside the same lock (QS-299).

    Holding the lock across the kill (not just the claim) is what makes last-wins
    hold for N≥3 concurrent starters: each claimant, serialized, sees exactly the
    single immediately-previous claimant and terminates it before the next
    claimant runs, so no middle run is orphaned. Claiming BEFORE the kill means
    the marker never momentarily shows a foreign-token-dead state (no false
    "interrupted"). On lock-acquire failure we skip preemption entirely and just
    best-effort claim — a duplicate seed is safe; racing the kill is not.
    """
    with _seed_lock() as locked:
        if not locked:
            # review-fix #03 (finding #3): on lock contention two seeds run
            # concurrently and both truncate/append the shared SEED_LOG, so the
            # follower's parsed progress line may momentarily jitter (e.g. jump
            # between the two runs' percentages). Purely cosmetic — outcome safety
            # is preserved (a duplicate/stale baseline is safe), so we accept the
            # jitter rather than add per-process log isolation.
            _emit("seed-testmon", "seed lock busy — skipping preemption (best-effort claim)")
            _write_seed_status(_SEED_STATE_RUNNING, **_running_fields(token, pid, pgid, started))
            return
        predecessor = _find_running_predecessor(token)
        _write_seed_status(_SEED_STATE_RUNNING, **_running_fields(token, pid, pgid, started))
        if predecessor is not None:
            pred_pid, pred_pgid = predecessor
            _terminate_process_group(pred_pgid, pred_pid)


def _write_completion_if_owner(token: str, state: str, **fields: object) -> None:
    """Write the `ok`/`incomplete` completion marker ONLY if the marker's token is
    still ours (QS-299, round-1 finding S-I2).

    A preempted predecessor is SIGTERM'd and normally dies before completing, but
    as belt-and-suspenders we re-acquire the lock, re-read, and refuse to stamp
    our (old) token over a live winner's marker — which would make the winner's
    own follower falsely report itself superseded. On a lock-acquire failure we
    still re-read unlocked and apply the same token guard (best-effort).
    """
    with _seed_lock():
        marker = _read_seed_marker()
        if marker is not None and marker.get("token") == token:
            _write_seed_status(state, token=token, **fields)


def seed_testmon(token: str | None = None, detached: bool = False) -> int:
    """Refresh `.testmondata` via `pytest --testmon`; no coverage, no verdict.

    Sanctioned non-gate subcommand (see the project-rules raw-`pytest`
    carve-out) used by `finish-task` to rebuild the main-worktree
    baseline after a merge. Returns 0 once the selection completes (a
    failing test still updates the DB — there is no pass/fail verdict);
    returns 3 when testmon is not importable.

    QS-286: writes the `SEED_STATUS` completion marker so the detached
    run (launched by `finish-task`) has a pollable signal — see
    `seed_testmon_status`.

    QS-299: `token` (a per-run uuid4 hex — auto-generated when the caller omits
    it, the required "every marker has a token" invariant) identifies THIS run
    so the follower can detect supersession. `detached` gates `os.setsid()`
    (finish-task's `nohup` launch passes it; a foreground manual run omits it to
    keep job control). At start-up the run claims the marker and preempts any
    still-running predecessor from an earlier task, all under an advisory lock;
    the completion write is token-guarded so a preempted run never clobbers the
    winner's marker.
    """
    token = token or uuid.uuid4().hex
    # QS-276 review-fix S2: probe ONLY testmon — seeding never invokes
    # diff-cover, so a missing diff-cover must not block the refresh.
    if not _testmon_available():
        _emit("seed-testmon", "pytest-testmon not importable — skipping")
        # QS-286: record the skip (no `running` marker on this path).
        # QS-299: the skip marker still carries the token (invariant).
        _write_seed_status(_SEED_STATE_SKIPPED, token=token, reason="pytest-testmon not importable")
        return 3
    # QS-299: detach into our own process group FIRST (only when --detached) so
    # the pgid we record covers the pytest/xdist tree a later preemptor kills.
    pgid = _detach_session() if detached else None
    # QS-283 A3: rebuild from scratch. The old code ran `pytest --testmon`
    # against the EXISTING DB, so an already-advanced baseline yielded
    # "0 changed" and the reseed did nothing — the QS_281 recovery dead end.
    # Purging first (+ clearing accumulated coverage, since seeding
    # establishes the baseline the NEXT `--impacted` accumulates onto) forces
    # a true full re-fingerprint (select-all) and prevents a stale `.coverage`
    # from re-introducing the desync A1 fixes.
    # QS-286: mark the run as started (after the probe, before the pytest
    # pass) so a status query mid-run reports "still running".
    # QS-299: claim the marker and preempt any earlier still-running seed under
    # the lock (read→claim→kill), then rebuild.
    started = time.time()
    _claim_and_preempt(token, os.getpid(), pgid, started)
    _rebuild_testmon_baseline()
    _emit("seed-testmon", "refreshing .testmondata (pytest --testmon)")
    result = _stream_pytest(_build_seed_testmon_cmd())
    # QS-276 review-fix NH4 (#03): a pytest exit code >= 2 means a
    # collection error / internal crash (NOT a mere test failure, which is
    # 1 and still updates the DB). Surface it as a warning so a partial /
    # unwritten `.testmondata` is observable — but stay best-effort:
    # finish-task runs this detached and a stale/absent baseline only
    # over-selects, so we still return 0.
    rc = result.get("returncode", 0)
    if rc >= 2:
        _emit("seed-testmon", f"warning: pytest exited {rc} (collection error/crash) — .testmondata may be incomplete")
    # QS-286: overwrite the marker on completion. rc < 2 means testmon wrote
    # `.testmondata` (0 = clean, 1 = failures but DB persisted — "ok" means
    # "baseline written", NOT "tests passed"); rc >= 2 (usage/collection
    # error, crash, or no-tests) means the baseline is suspect → "incomplete".
    # No `pid` in the completion marker: the process is finishing, so the
    # reader's liveness check only ever consumes the `running` marker's pid
    # (review-fix #04).
    # QS-299: token-guarded — a preempted predecessor must NOT stamp its old
    # token over the live winner's marker.
    _write_completion_if_owner(
        token,
        _SEED_STATE_OK if rc < 2 else _SEED_STATE_INCOMPLETE,
        started=started,
        finished=time.time(),
        returncode=rc,
    )
    return 0


def _build_seed_testmon_cmd() -> list[str]:
    """Build the `--seed-testmon` baseline-refresh pytest argv.

    Runs the whole suite under `--testmon` to (re)build `.testmondata`;
    no coverage, no verdict. Parallelized with xdist when it is available —
    seeding the baseline is the heaviest testmon pass (a full select-all),
    so it benefits the most from `-n auto`.

    NH1 (review-fix #05): unlike the inner-loop `_build_testmon_cmd`, this
    deliberately does NOT `--ignore tests/test_quality_gate.py`. Seeding is
    the FULL baseline — the testmon self-tests must be fingerprinted too,
    or a later change to the gate would force a select-all. Do not mirror
    the inner-loop `--ignore` here (it would leave the baseline incomplete).
    """
    cmd = [VENV_PYTHON, "-m", "pytest", "--testmon", "-q"]
    workers = _pytest_workers()
    if workers is not None:
        cmd.extend(["-n", workers])
    return cmd


def _fmt_seed_time(value: object) -> str:
    """Render a marker epoch timestamp as a readable UTC ISO string (QS-286).

    `started`/`finished` are stored as raw `time.time()` floats; format them
    for display only (the stored marker format is unchanged). A missing or
    non-numeric value (torn/hand-edited marker) yields the readable
    "an unknown time" placeholder rather than a bare float or `None`.

    Non-finite (`inf`/`-inf`/`NaN` — `json.loads` accepts these literals) and
    out-of-range epochs are also placeholdered rather than crashing the
    read-only query: `math.isfinite` rejects the former and the `try/except`
    catches `datetime.fromtimestamp` overflow on a huge finite magnitude
    (review-fix #03).
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            # A huge int raises `OverflowError` in `math.isfinite` itself
            # (caught below), so the finiteness check lives inside the
            # try/except rather than as a short-circuit guard condition.
            if math.isfinite(value):
                return datetime.fromtimestamp(value, tz=UTC).isoformat(timespec="seconds")
        except (OverflowError, ValueError, OSError):
            pass
    return "an unknown time"


def seed_testmon_status() -> int:
    """Report the detached `--seed-testmon` run's status (QS-286).

    Read-only non-gate subcommand — invokes NO pytest, coverage, or testmon
    import; it only stat/reads the `SEED_STATUS` marker and checks PID
    liveness. Prints a human answer and returns a scriptable exit code on a
    deliberately small 4-code contract: 0 = ok / safe to close; 4 = still
    running / keep the terminal open; 1 = not trustworthy, rerun (interrupted,
    incomplete, or skipped); 3 = no readable status (missing or unparseable).

    The reader TRUSTS the marker (best-effort) — it does not cross-check that
    `.testmondata` still exists for an `ok` verdict. It defends against a
    malformed marker (review-fix #01): a non-`dict` payload, an unrecognized
    `state`, or a `running` marker whose `pid` is missing/non-int all route to
    the "unreadable → 3" path rather than crashing, and display-only fields
    that are absent print a readable placeholder instead of `None`.
    """
    def _unreadable() -> int:
        print("The baseline refresh status is unreadable.")
        return 3

    # QS-299: `_read_seed_marker()` collapses missing/unreadable/non-dict to
    # None, so re-check `exists()` first to keep the two DISTINCT messages
    # ("no baseline recorded" vs "unreadable") this command is contracted on.
    if not SEED_STATUS.exists():
        print("No baseline refresh has been recorded.")
        return 3
    marker = _read_seed_marker()
    # Missing (raced away), unreadable JSON, or a parseable-but-non-object
    # payload (`[1]`, `5`, `null`, `"x"`) all route to the unreadable path
    # rather than letting `.get` raise.
    if marker is None:
        return _unreadable()

    state = marker.get("state")
    if state == _SEED_STATE_OK:
        print(
            f"Baseline written at {_fmt_seed_time(marker.get('finished'))} "
            "(tests may have failed) — safe to close this terminal."
        )
        return 0
    if state == _SEED_STATE_RUNNING:
        pid = marker.get("pid")
        # `_pid_alive` calls `os.kill(pid, 0)`; a `running` marker whose pid is
        # not a positive, non-bool int is unreadable. Excluding bool (an int
        # subclass) and pid <= 0 is deliberate: `os.kill(0, 0)` targets the
        # caller's process group and `os.kill(-1, 0)` every signalable process
        # — both would spuriously report "still running" (review-fix #02).
        if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
            return _unreadable()
        if _pid_alive(pid):
            print(
                f"Still running (pid {pid}, started {_fmt_seed_time(marker.get('started'))}) "
                "— keep this terminal open."
            )
            return 4
        print(
            f"Interrupted (pid {pid} no longer running) — `.testmondata` "
            "may be partial; rerun the refresh."
        )
        return 1
    if state == _SEED_STATE_INCOMPLETE:
        print(
            f"Finished with errors (exit {marker.get('returncode', 'unknown')}) — "
            "`.testmondata` may be partial; rerun the refresh."
        )
        return 1
    if state == _SEED_STATE_SKIPPED:
        print(
            f"Refresh was skipped ({marker.get('reason', 'unknown reason')}) — no baseline was "
            "written; rerun if needed."
        )
        return 1
    # Any other/absent state value is an unreadable status.
    return _unreadable()


# QS-299: inline follower constants (plain module constants — no env knobs).
_SEED_FOLLOW_INTERVAL_S = 5
# QS-299 review-fix #01 (findings #1/#7): the startup grace now also covers a
# stale FOREIGN-token marker left by a previous task — the follower launches
# right after the seed's `nohup`, but the seed only claims the marker after
# interpreter start + `import quality_gate` + `_testmon_available()` +
# `_detach_session()`. Until this follower has observed its OWN token claim the
# marker at least once, a missing OR foreign-token marker means "my seed hasn't
# claimed yet" — keep polling within this window rather than mis-reporting a
# supersession. Widened to 12 polls (~60 s) so a slow interpreter cold-start
# can't exhaust the grace.
#
# review-fix #05 (finding #5), record-only: this ~60 s is a DELIBERATE tuned
# trade-off. A missing marker that persists the whole grace returns exit 3
# ("unreadable"); under 3-4 saturating parallel seeds a detached interpreter
# cold-start could in theory exceed 60 s and yield a mildly-misleading exit-3
# advisory — but cleanup has already finished and the seed still completes
# safely, so the consequence is cosmetic. Do NOT retune without re-measuring.
_SEED_FOLLOW_MAX_WAIT_S = 2700  # 45 min
_SEED_STARTUP_GRACE_POLLS = 12  # ~60 s at the 5 s poll interval
# The progress line `_stream_pytest` synthesizes (verified live under `-n auto`):
#   `  pytest: 21% (72/330) | passed=72 failed=0 errors=0`
# Capture pct / current / total; deliberately does NOT match the sibling
# `  pytest: done (…)` completion line.
_SEED_PROGRESS_RE = re.compile(r"pytest:\s+(\d+)%\s+\((\d+)/(\d+)\)")
# QS-299 review-fix #01 (finding #5): only the trailing slice of the (possibly
# large, growing) seed log is scanned each poll — enough to hold the latest
# `pytest: NN% (…)` milestone line, so the follower stays O(1)-per-poll instead
# of O(filesize).
_SEED_LOG_TAIL_BYTES = 8192


def _read_seed_log_tail() -> str:
    """Read the TAIL of the shared `SEED_LOG` (QS-299), best-effort — "" when
    missing/unreadable.

    Seeks to the last `_SEED_LOG_TAIL_BYTES` and decodes only that slice, so a
    long full-suite refresh (a log that grows for up to 45 min) does not cost an
    O(filesize) re-read + re-scan on every 5 s poll. `_parse_seed_progress` takes
    the last match, and the newest milestone line is always well within the tail,
    so the trailing window preserves the parse result. A preempting seed
    truncates this shared log, but the follower only parses it AFTER confirming
    the marker still carries its own token, so it never mis-reads a winner's log
    tail. Patchable seam for tests.
    """
    try:
        with open(SEED_LOG, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - _SEED_LOG_TAIL_BYTES))
            data = fh.read()
    except OSError:
        return ""
    return data.decode("utf-8", "replace")


def _parse_seed_progress(log_text: str) -> tuple[int, int, int] | None:
    """Return `(pct, current, total)` from the LAST `pytest: NN% (cur/total)` line
    in `log_text`, or None when none match (QS-299).

    Takes the last match so the freshest milestone wins; values are taken
    directly (no `round()`).
    """
    matches = _SEED_PROGRESS_RE.findall(log_text)
    if not matches:
        return None
    pct, current, total = matches[-1]
    return int(pct), int(current), int(total)


def _fmt_elapsed(seconds: float) -> str:
    """Render a wall-clock elapsed span as `mm:ss` (QS-299)."""
    total = max(0, int(seconds))
    return f"{total // 60:02d}:{total % 60:02d}"


def _marker_elapsed(marker: dict) -> float:
    """Wall-clock age of the seed from its `started` epoch: `now - started`
    (QS-299), so a later re-attach still shows the true age. 0.0 for a
    missing / non-finite `started`."""
    started = marker.get("started")
    if isinstance(started, (int, float)) and not isinstance(started, bool):
        try:
            if math.isfinite(started):
                return max(0.0, time.time() - float(started))
        except (OverflowError, ValueError):
            pass
    return 0.0


def _marker_pid(marker: dict) -> int | None:
    """Positive, non-bool int `pid` from a marker, else None (QS-299)."""
    pid = marker.get("pid")
    if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
        return pid
    return None


def _print_seed_progress(marker: dict) -> None:
    """Print one progress line for a `running` poll (QS-299).

    `refreshing baseline: N/M tests (pct%) - elapsed mm:ss` when the log tail is
    parseable, degrading to `refreshing baseline: elapsed mm:ss` otherwise.

    QS-299 review-fix #01 (finding #2): the line is plain ASCII (no `·`) so it
    can never raise `UnicodeEncodeError` when the harness pipes the follower's
    stdout under a non-UTF-8 locale (`LANG=C`).
    """
    elapsed = _fmt_elapsed(_marker_elapsed(marker))
    prog = _parse_seed_progress(_read_seed_log_tail())
    if prog is not None:
        pct, current, total = prog
        print(f"refreshing baseline: {current}/{total} tests ({pct}%) - elapsed {elapsed}")
    else:
        print(f"refreshing baseline: elapsed {elapsed}")


# QS-299 follower verdict lines (plain ASCII — review-fix #01 finding #2 — so a
# harness piping stdout under a non-UTF-8 locale never raises UnicodeEncodeError).
_FOLLOW_MSG_OK = "[OK] baseline refresh complete - safe to close this terminal."
_FOLLOW_MSG_PARTIAL = "`.testmondata` may be partial - rerun the refresh."
_FOLLOW_MSG_UNREADABLE = "The baseline refresh status is unreadable."
# QS-299 review-fix #03 (finding #1): once a foreign token owns the marker after
# THIS run owned it, we genuinely cannot tell whether our run completed `ok(T)`
# (then got overwritten by a parallel `running(U)`) or was preempted mid-run —
# the token-guarded completion write means `ok(T)` is already gone by the time
# the poll lands on `running(U)`, and the reverse is forbidden. So the verdict is
# honest uncertainty, not a definite "this run was stopped".
_FOLLOW_MSG_TAKEN_OVER = (
    "Another baseline refresh now holds the marker; this run either completed or "
    "was superseded - check `python scripts/qs/quality_gate.py --seed-testmon-status`. "
    "Safe to close this terminal."
)
# QS-299 review-fix #02 (finding #3): a foreign marker that persists the whole
# startup grace might just mean this run's seed was slow to claim (saturated
# parallel cold-start), so the verdict is phrased as uncertainty, not a definite
# supersession.
_FOLLOW_MSG_UNCONFIRMED = (
    "Could not confirm this baseline refresh started; another refresh holds the "
    "marker - check `python scripts/qs/quality_gate.py --seed-testmon-status`. "
    "Safe to close this terminal."
)


def _follow_own_terminal_verdict(marker: dict) -> int | None:
    """Map a MY-token marker in a terminal state to its follower exit code,
    printing the verdict line; return None for a non-terminal (`running`) or
    unknown state (QS-299).
    """
    state = marker.get("state")
    if state == _SEED_STATE_OK:
        print(_FOLLOW_MSG_OK)
        return 0
    if state == _SEED_STATE_INCOMPLETE:
        print(_FOLLOW_MSG_PARTIAL)
        return 1
    if state == _SEED_STATE_SKIPPED:
        reason = marker.get("reason", "unknown reason")
        print(
            f"Refresh was skipped ({reason}) - no baseline was written; "
            "safe to close this terminal, rerun if needed."
        )
        return 1
    return None


def seed_testmon_follow(token: str) -> int:
    """Stream the detached `--seed-testmon` run's progress inline until it reaches
    a terminal state, returning a completion exit code (QS-299).

    Read-only — NO pytest / coverage / testmon import; it only reads the
    `SEED_STATUS` marker (`_read_seed_marker`) and the `SEED_LOG` tail. All
    printed lines are plain ASCII so piping under a non-UTF-8 locale can't raise.
    The exit table (`token` = my `--seed-token`):

      0  my token `ok`                          - refresh complete, safe to close
      5  a foreign token owns the marker        - either (a) it owned it AFTER our
         token did (this run completed or was superseded — indistinguishable, see
         below), or (b) a foreign token held it for the whole startup grace
         (unconfirmed start); BOTH cases are safe-to-close, exit 5
      1  my token `incomplete` / `running`-dead / `skipped`
      4  no terminal state within max wait      - keep terminal open / re-attach
      3  marker missing/unreadable past the startup grace

    Supersession vs startup (review-fix #01, finding #1): tokens are unordered
    uuid4, so a foreign token is indistinguishable from a genuinely fresher one.
    Until this follower has observed its OWN token own the marker at least once
    (`own_token_seen`), a missing OR foreign-token marker just means "my seed
    hasn't claimed yet" — poll within the startup grace instead of declaring
    supersession.

    Completed-vs-superseded is BEST-EFFORT (review-fix #03, finding #1): the
    single shared marker is token-guarded, so the on-disk history is
    `running(T) → ok(T) → running(U)` (a parallel task overwrites our completed
    marker) or `running(T) → running(U)` (we were preempted mid-run). Either way
    `ok(T)` is gone by the time a poll lands on `running(U)`, and the follower
    cannot tell the two apart — so on the own-token→foreign path it reports honest
    uncertainty (`_FOLLOW_MSG_TAKEN_OVER`, exit 5), never a false "this run was
    stopped". The outcome is safe regardless: a valid baseline exists (ours or the
    winner's, which is still rebuilding).

    The `_SEED_FOLLOW_MAX_WAIT_S` deadline is enforced at the TOP of the loop
    (review-fix #02, finding #4) so EVERY path — startup wait, no-marker re-poll,
    running-alive — honors the same upper bound. Every heavy operation
    (`time.sleep`/`time.monotonic`/`time.time`, `_read_seed_marker`,
    `_pid_alive`, the log-tail read) is a patchable seam so the whole loop is
    unit-testable without real processes or sleeps.
    """

    def _startup_wait() -> None:
        """Emit the startup-wait line + sleep one interval (review-fix #02 #5:
        one definition shared by the foreign- and missing-marker grace paths)."""
        print("waiting for baseline refresh to start...")
        time.sleep(_SEED_FOLLOW_INTERVAL_S)

    deadline = time.monotonic() + _SEED_FOLLOW_MAX_WAIT_S
    # review-fix #05 (finding #4): derive the human-readable wait from the
    # constant so the exit-4 message can never drift if it is retuned.
    max_wait_min = _SEED_FOLLOW_MAX_WAIT_S // 60
    startup_polls = 0
    own_token_seen = False
    while True:
        # Finding #4: universal upper bound — no path can loop past the deadline.
        if time.monotonic() >= deadline:
            print(
                f"Still running after {max_wait_min}m - keep this terminal open, or re-attach: "
                f"python scripts/qs/quality_gate.py --seed-testmon-follow --seed-token {token}"
            )
            return 4

        marker = _read_seed_marker()

        # --- The marker carries MY token: I own it now. ---
        if marker is not None and marker.get("token") == token:
            own_token_seen = True
            verdict = _follow_own_terminal_verdict(marker)
            if verdict is not None:
                return verdict
            if marker.get("state") == _SEED_STATE_RUNNING:
                pid = _marker_pid(marker)
                if pid is None or not _pid_alive(pid):
                    # R1 re-poll (cosmetic polish): a preemptor claims BEFORE the
                    # kill, so a `running`+dead observation is almost always a
                    # transient sub-poll race. Sleep one interval and re-read once
                    # before concluding "interrupted".
                    time.sleep(_SEED_FOLLOW_INTERVAL_S)
                    repoll = _read_seed_marker()
                    if repoll is None or repoll.get("token") != token:
                        # The marker flipped (superseded / completed / vanished) —
                        # let the top of the loop re-classify it.
                        continue
                    if repoll.get("state") == _SEED_STATE_RUNNING:
                        repoll_pid = _marker_pid(repoll)
                        if repoll_pid is None or not _pid_alive(repoll_pid):
                            print(_FOLLOW_MSG_PARTIAL)
                            return 1
                    # Still running+alive, or flipped to a terminal state under my
                    # token — re-loop and let the top re-classify.
                    continue
                # NOTE (finding #8): `_pid_alive` is pid-based, so in the rare
                # event the detached seed dies and the OS reuses its pid, this
                # streams stale "progress" until the deadline, then exits 4
                # advising re-attach. Benign (advisory only); a pid-generation
                # guard would be over-engineering for this low-likelihood case.
                _print_seed_progress(marker)
                time.sleep(_SEED_FOLLOW_INTERVAL_S)
                continue
            # Any other/absent state under my token is an unreadable status.
            print(_FOLLOW_MSG_UNREADABLE)
            return 3

        # --- Startup phase: our seed hasn't been observed owning the marker. ---
        if not own_token_seen:
            if startup_polls < _SEED_STARTUP_GRACE_POLLS:
                startup_polls += 1
                _startup_wait()
                continue
            # Grace elapsed without our claim.
            if marker is not None:
                # A foreign token held the marker the whole window: possibly a
                # genuinely fresher run, possibly just our own slow cold-start.
                # Report the uncertainty rather than a definite supersession.
                print(_FOLLOW_MSG_UNCONFIRMED)
                return 5
            print(_FOLLOW_MSG_UNREADABLE)
            return 3

        # --- We owned the marker before; a foreign token now owns it. ---
        if marker is not None:
            # review-fix #03 (finding #1): the token-guarded single marker makes
            # our completed `ok(T)` unrecoverable once `running(U)` is claimed
            # (and the reverse write is forbidden), so we cannot distinguish
            # "completed then overwritten" from "preempted mid-run". Report honest
            # uncertainty (exit 5) rather than a false "this run was stopped".
            # Both are safe-to-close: a valid baseline exists either way.
            print(_FOLLOW_MSG_TAKEN_OVER)
            return 5

        # --- No readable marker after we owned it — re-read once, else exit 3. ---
        time.sleep(_SEED_FOLLOW_INTERVAL_S)
        if _read_seed_marker() is None:
            print(_FOLLOW_MSG_UNREADABLE)
            return 3
        continue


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

CI_JOBS = ("lint", "typecheck", "shard", "aggregate", "doc-drift")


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
    """Ruff lint and format check, on the product and on the harness scripts."""
    lint = _step("ruff_lint", _ruff_cmd("check"))
    fmt = _step("ruff_format", _ruff_cmd("format", "--check"))
    return lint or fmt


def ci_typecheck() -> int:
    """mypy, on the product package."""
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
    cmd = [VENV_PYTHON, "-m", "pytest", "tests/", "--collect-only", "-q"]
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


def full_suite() -> int:
    """The whole suite in one pytest run, at 100% coverage."""
    cmd = [
        VENV_PYTHON,
        "-m",
        "pytest",
        "tests/",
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
            "Fast iteration mode: run only the cited test paths (files "
            "or directories) with sysmon; skip ruff/mypy/"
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
            "Refresh .testmondata via `pytest --testmon` (no coverage, no verdict). "
            "Mutex with --impacted/--quick."
        ),
    )
    parser.add_argument(
        "--seed-testmon-status",
        action="store_true",
        help=(
            "Report the detached --seed-testmon run's completion status "
            "(read-only; no pytest). Exit 0=ok/safe to close, 4=still running, "
            "1=rerun, 3=no readable status. Mutex with the same modes as "
            "--seed-testmon."
        ),
    )
    parser.add_argument(
        "--seed-testmon-follow",
        action="store_true",
        help=(
            "QS-299: stream the detached --seed-testmon run's progress inline "
            "until it reaches a terminal state (read-only; no pytest). Requires "
            "--seed-token. Exit 0=ok/safe to close, 5=superseded, 1=rerun, "
            "4=still running, 3=no readable status. Mutex with the same modes as "
            "--seed-testmon."
        ),
    )
    parser.add_argument(
        "--seed-token",
        default=None,
        metavar="T",
        help=(
            "QS-299: per-run token (uuid4 hex) tying a --seed-testmon run to its "
            "--seed-testmon-follow so supersession is detectable. Only valid with "
            "--seed-testmon or --seed-testmon-follow."
        ),
    )
    parser.add_argument(
        "--detached",
        action="store_true",
        help=(
            "QS-299: detach --seed-testmon into its own session/process group "
            "(os.setsid) so a later run can preempt the whole pytest tree. "
            "finish-task passes this on the nohup launch; omit it for a "
            "foreground manual run. Only valid with --seed-testmon."
        ),
    )
    args = parser.parse_args()

    # --impacted is a self-contained inner-loop gate with its own selection
    # + coverage semantics, incompatible with --quick's bare-pytest run.
    if args.impacted and args.quick:
        parser.error("you cannot combine --impacted with --quick")

    # --lane-check is a self-contained read-only subcommand, incompatible
    # with every other execution mode (including the seed trio below).
    if args.lane_check and (args.impacted or args.quick):
        parser.error("you cannot combine --lane-check with --impacted or --quick")
    if args.lane_check and (
        args.seed_testmon or args.seed_testmon_status or args.seed_testmon_follow
    ):
        parser.error(
            "you cannot combine --lane-check with --seed-testmon, "
            "--seed-testmon-status, or --seed-testmon-follow"
        )
    # --ci runs one fixed job; it combines with no other mode.
    if args.ci and (
        args.impacted
        or args.quick
        or args.lane_check
        or args.seed_testmon
        or args.seed_testmon_status
        or args.seed_testmon_follow
    ):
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

    # QS-299 review-fix #02 (finding #2): the three seed subcommands are pairwise
    # mutually exclusive. ONE centralized, symmetric check (order-independent)
    # rather than relying on each mode's list happening to name the others — so a
    # future refactor of any single list can't let one silently win via main()'s
    # dispatch ordering.
    if sum((args.seed_testmon, args.seed_testmon_status, args.seed_testmon_follow)) > 1:
        parser.error(
            "--seed-testmon, --seed-testmon-status, and --seed-testmon-follow are "
            "mutually exclusive"
        )

    # The seed subcommands are not gate modes: combining one with an
    # execution mode would silently drop it (main()'s dispatch order), so the
    # conflict is a usage error. (Cross-seed pairs are handled above.)
    for flag, given in (
        ("--seed-testmon", args.seed_testmon),
        ("--seed-testmon-status", args.seed_testmon_status),
        ("--seed-testmon-follow", args.seed_testmon_follow),
    ):
        if given and (args.impacted or args.quick):
            parser.error(f"you cannot combine {flag} with --impacted or --quick")

    # QS-299: --seed-token is meaningful only with --seed-testmon (identifies the
    # run) or --seed-testmon-follow (identifies the run to track); elsewhere it is
    # a usage error. --seed-testmon-follow REQUIRES it (it cannot detect
    # supersession without knowing its own token). --detached is valid only with
    # --seed-testmon (it gates the setsid detach of the seeding process).
    if args.seed_token is not None and not (args.seed_testmon or args.seed_testmon_follow):
        parser.error("--seed-token is only valid with --seed-testmon or --seed-testmon-follow")
    # QS-299 review-fix #01 (finding #3): reject an empty / whitespace-only token
    # for BOTH subcommands. `seed_testmon("")` would treat it as absent (fresh
    # uuid), while `seed_testmon_follow("")` could never match a real uuid marker
    # — an inconsistency a follower launched with a blank token can never recover
    # from. Fail loudly at the CLI instead of silently mismatching.
    if args.seed_token is not None and not args.seed_token.strip():
        parser.error("--seed-token must not be empty or whitespace")
    # QS-299 review-fix #04 (finding #4): normalize the token by trimming
    # surrounding whitespace so the seed and its follower compare strictly
    # identical values (harmless today — both read the same shell var — but keeps
    # the marker token clean and the equality robust).
    if args.seed_token is not None:
        args.seed_token = args.seed_token.strip()
    if args.seed_testmon_follow and args.seed_token is None:
        parser.error("--seed-testmon-follow requires --seed-token")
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
        mode = (
            "single-process"
            if _pytest_workers() is None
            else f"xdist above {_SERIAL_MAX_TESTS} tests"
        )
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

    # `--seed-token` is guaranteed present by the usage-error check above.
    if args.seed_testmon_follow:
        sys.exit(seed_testmon_follow(args.seed_token))

    if args.seed_testmon:
        sys.exit(seed_testmon(token=args.seed_token, detached=args.detached))

    if args.seed_testmon_status:
        sys.exit(seed_testmon_status())

    if args.ci:
        artifacts = Path(args.artifacts).resolve() if args.artifacts else REPO_ROOT
        sys.exit(run_ci_job(args.ci, shard=args.shard, artifacts=artifacts, branch=args.branch))

    sys.exit(full_run())


if __name__ == "__main__":
    main()

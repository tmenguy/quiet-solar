#!/usr/bin/env python3
"""Quiet Solar's quality gate: the one place tests, lint, type checks and coverage are run.

`scripts/project/verify.sh`, which the harness calls, maps its verbs to the
modes: `check` is `--check`, `test` is `--quick`, `test-impacted` is
`--impacted`, `test-all` is `--test-all`; `scripts/project/after_merge.sh`
is `--after-merge`. The project's CI workflow, `pr-quality.yml`, calls the
`--ci` jobs directly. The gate imports and starts nothing of the harness's,
and leaves it out of every run, its tests (`SPHarness/tests`) included:
it is a submodule, whose code its own repository checks.

Usage:
    python scripts/quality_gate.py --check
    python scripts/quality_gate.py --quick PATH [PATH ...]
    python scripts/quality_gate.py --impacted
    python scripts/quality_gate.py --test-all
    python scripts/quality_gate.py --ci JOB [--shard N] [--artifacts DIR]
    python scripts/quality_gate.py --after-merge WORKTREE
    python scripts/quality_gate.py --seed-testmon [--detached]
    python scripts/quality_gate.py --adopt-testmon PATH

Modes:
    --check                  Ruff (lint and format), mypy and translations, no
                             test: the checks the changed paths call for, or
                             all of them when the changed paths are unknown.
    --quick PATH [PATH ...]  The cited test paths (files, directories or node
                             ids) only, no coverage. For iterating on a test.
    --impacted               The tests the change set can affect: the ones
                             testmon selects and the ones it cannot see; 100%
                             coverage of the changed lines (diff-cover).
    --test-all               The whole suite at 100% coverage.
    --ci JOB                 One job of `.github/workflows/pr-quality.yml`:
                             lint, typecheck, shard (with --shard N),
                             aggregate. --artifacts DIR is where a shard writes
                             its coverage data, JUnit report and test count, and
                             where aggregate reads them (default: the repo root).
    --after-merge WORKTREE   Run in the main checkout after the merge of the
                             task whose worktree is WORKTREE: give main a
                             testmon baseline for its new head — the
                             worktree's (--adopt-testmon) when main's tree is
                             the worktree's and it has one, else a detached
                             seed. Prints one line.
    --seed-testmon           Build a new .testmondata with `pytest --testmon`
                             (no coverage, no verdict) beside the current one,
                             the product's tests (env `default`), and replace
                             it when the run succeeds.
    --adopt-testmon PATH     Replace .testmondata with a copy of the baseline at
                             PATH, when that one is usable and no seed runs
                             here.

The change set comes from two variables, set together or not at all:
`SPH_BASE`, the commit to compare with, and `SPH_CHANGED_FILES`, a file that
lists the changed paths, one per line. Without them, `--impacted` compares
with `origin/$GITHUB_BASE_REF`, else `origin/main`, and everything counts as
changed.

`--ci`, `--test-all` and `--check` without the changed paths are a dumb
path: fixed commands in a fixed order, each with its own output. They use no
cache and no testmon, so a shortcut that goes wrong locally cannot turn CI
green.

Exit codes:
    0 = pass
    1 = a check or a test failed (--ci exits with the failing command's
        code); --after-merge: the seed could not start
    2 = argument error, or a missing tool: --check, --quick, --impacted,
        --test-all
    3 = --seed-testmon: testmon not importable
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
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
from typing import Any, NamedTuple

# Resolve paths relative to repo root
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
# The harness's tests: its own run's, left out of every pytest run here.
HARNESS_TESTS = "SPHarness/tests"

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
# mypy run on the product and on every factory Python file of this repository (a
# guard test in `tests/test_quality_gate.py` keeps that true); only the coverage
# requirement stops at the product. An entry ending in `/` is a directory, any
# other a file.
PRODUCT_PACKAGE = "custom_components/quiet_solar/"
LINT_TARGETS = (
    "custom_components/quiet_solar/",
    "scripts/",
    "tests/test_quality_gate.py",
)


# diff-cover runs through the interpreter, like ruff and mypy: a CI runner
# has no `venv/bin`, only the interpreter the tools were installed into.
_DIFF_COVER_CMD = [VENV_PYTHON, "-m", "diff_cover.diff_cover_tool"]


def _ruff_cmd(*args: str) -> list[str]:
    """A ruff command over `LINT_TARGETS`: the one CI runs and the one `--check` runs."""
    return [VENV_PYTHON, "-m", "ruff", *args, *LINT_TARGETS]


def _mypy_cmd() -> list[str]:
    """The mypy command over `LINT_TARGETS`, shared by CI and `--check`."""
    return [VENV_PYTHON, "-m", "mypy", *LINT_TARGETS]


def _in_lint_targets(p: str) -> bool:
    """True iff repo-relative path `p` lies under a directory entry of `LINT_TARGETS` or is a file entry."""
    return any(p.startswith(t) if t.endswith("/") else p == t for t in LINT_TARGETS)


def _run(cmd: list[str], cwd: str | None = None, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    """Run a subprocess from `cwd` (the repo root by default), capturing stdout/stderr as UTF-8 with replacement.

    A timeout is a non-zero `CompletedProcess` (returncode 124, the
    partial output kept) rather than a raised `TimeoutExpired`, and a missing
    executable returncode 127 (the tooling probes read it as "unavailable"):
    callers handle every failure through the return code.
    """
    try:
        return subprocess.run(
            cmd, capture_output=True, encoding="utf-8", errors="replace", cwd=cwd or str(REPO_ROOT), timeout=timeout
        )
    except subprocess.TimeoutExpired as exc:
        out, err = (
            value.decode("utf-8", "replace") if isinstance(value, bytes) else value or ""
            for value in (exc.stdout, exc.stderr)
        )
        note = f"timed out after {timeout}s"
        return subprocess.CompletedProcess(
            cmd, 124, stdout=out, stderr=f"{err}\n{note}".strip() if err.strip() else note
        )
    except FileNotFoundError as exc:
        return subprocess.CompletedProcess(cmd, 127, stdout="", stderr=str(exc))


def _emit(name: str, line: str) -> None:
    """Write `[name] line` to stderr."""
    print(f"[{name}] {line.rstrip()}", file=sys.stderr)


def _failed_id_lines(stdout_lines: list[str]) -> list[str]:
    """The `FAILED ` and `ERROR ` lines of pytest's short test summary, whole and in order.

    Only the lines after the separator holding `short test summary info`
    (`-ra` makes pytest write it): a captured log record before it
    (`ERROR    module:file.py:12 …`) is not a failing test.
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


class _ChangeSet(NamedTuple):
    """What the caller says changed: `base`, the commit to compare with, and `paths`, relative to the repo root;
    both None when it does not say, and everything then counts as changed."""

    base: str | None = None
    paths: list[str] | None = None


def _take_change_set() -> _ChangeSet:
    """The change set of `SPH_BASE` and `SPH_CHANGED_FILES`, taken out of the environment: a test the gate runs
    must not inherit them. One without the other, or a file that cannot be read, says nothing."""
    base = os.environ.pop("SPH_BASE", "")
    listing = os.environ.pop("SPH_CHANGED_FILES", "")
    if not base or not listing:
        return _ChangeSet()
    try:
        # Split on the newline alone: `splitlines` would also cut a path at a form feed or a `\u2028`.
        text = Path(listing).read_bytes().decode("utf-8")
    except (OSError, ValueError) as exc:
        _emit("change-set", f"warning: {listing} cannot be read ({exc}) — everything counts as changed")
        return _ChangeSet()
    return _ChangeSet(base, [path for path in text.split("\n") if path])


# How to rerun failing tests.
_RERUN = "rerun: bash scripts/project/verify.sh test"


def _importable(*modules: str) -> bool:
    """True when every module of `modules` is importable from `VENV_PYTHON`, the interpreter the tools run under.

    Asked of that interpreter, not of this process: the gate may be started
    by another Python, whose packages say nothing of the tools'.
    """
    probe = f"import importlib.util as u, sys; sys.exit(0 if all(u.find_spec(m) for m in {modules!r}) else 1)"
    return _run([VENV_PYTHON, "-c", probe]).returncode == 0


def _failure_code(*modules: str) -> int:
    """The exit code of a failed run of the tools `modules`: 2 when one is not importable, for nothing was tested or
    checked; else 1, whatever the tool's own code."""
    if _importable(*modules):
        return 1
    _emit("tools", f"not all importable: {', '.join(modules)} — install requirements_test.txt")
    return 2


_HAS_XDIST_CACHE: bool | None = None


def _has_xdist() -> bool:
    """Return True when `pytest-xdist` is importable (`_importable`).

    Cached after the first call via `_HAS_XDIST_CACHE` to avoid repeated probes.
    """
    global _HAS_XDIST_CACHE  # noqa: PLW0603 — module-level cache
    if _HAS_XDIST_CACHE is None:
        _HAS_XDIST_CACHE = _importable("xdist")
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

# Bound the collect-only probe, matching `_GIT_TIMEOUT_SECONDS` /
# `_DIFF_COVER_TIMEOUT_SECONDS`: nothing on the inner-loop hot path may block
# indefinitely. Generous, since a cold whole-tree collection legitimately takes
# 3-6 s; expiry degrades to "unknown" (`-n auto`), never to a wrong count.
_COLLECT_TIMEOUT_SECONDS = 60.0

# Bound for reaping an already-killed probe. Short: the child is dead, so this
# only waits on pipes a grandchild might still hold.
_COLLECT_REAP_TIMEOUT_SECONDS = 5.0


def _collect_test_count(targets: list[str]) -> int | None:
    """Return the number of product tests `pytest --collect-only -q` finds under `targets` (the harness's
    tests ignored, QS-547).

    QS-290 (S-1): extracted from `_stream_pytest` so ONE probe can serve
    two consumers — the progress denominator AND the xdist-or-serial worker
    decision in `check_pytest_files`.

    Returns `None` — explicitly NOT 0 — when the count is unknown, because
    `None` must degrade to `-n auto` while `0` is an authoritative count that
    takes the serial fast path. Unknown means:

    - the count line is absent (an unexpected pytest output format);
    - **the probe timed out** — every other inner-loop subprocess here is
      bounded (`_run`'s `timeout`, used for diff-cover), so an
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
    count_cmd = [VENV_PYTHON, "-m", "pytest", "--collect-only", "-q", *targets, _HARNESS_IGNORE]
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
      tree but the harness tests. That is the product seed's (`seed_testmon`)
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
        total_tests = _collect_test_count([str(TESTS_DIR)]) or 0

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


# Every pytest run leaves the harness's tests out, even one given a directory that holds them.
_HARNESS_IGNORE = f"--ignore={HARNESS_TESTS}"


def check_pytest_files(test_files: list[str]) -> dict:
    """Run pytest on specific test paths (files, directories or node ids), no coverage.

    Serves `--quick` and the extra tests of `--impacted`. A directory that
    holds the harness's tests runs without them.

    Serial fast path: xdist's spin-up (one whole-target collection per
    worker, each re-importing the HA-heavy conftest) costs several seconds
    regardless of how few tests run. Measured on a 43-test target: serial
    11.5 s vs xdist 16.8 s (pytest phase). So a target at or below
    `_SERIAL_MAX_TESTS` runs single-process, and says so. One
    `--collect-only` probe (`_collect_test_count`) serves BOTH that
    decision and the progress denominator. A missing xdist falls back to
    serial silently.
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
    cmd = [VENV_PYTHON, "-m", "pytest", *abs_files, _HARNESS_IGNORE, "-q", "-o", "console_output_style=count"]
    if workers is not None:
        cmd.extend(["-n", workers])
    # An unknown count (`None`) must NOT be forwarded: `_stream_pytest` would
    # read it as "collect the whole tree yourself" and spawn a second probe. It
    # maps to the explicit learn-from-the-stream sentinel rather than to `0`,
    # which is a real (authoritative) count.
    return _stream_pytest(cmd, total_tests=count if count is not None else _LEARN_FROM_STREAM)


def _captured_check(name: str, cmd: list[str]) -> dict:
    """Run one lint/type command with its output captured, for `--check` on known changed paths.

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

    The one translations check, for `--check` and CI's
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


# The order `--check` reports its checks in, on known changed paths.
_CHEAP_GATE_ORDER = ("ruff_format", "ruff_lint", "mypy", "translations")

# The one-line reproduce / fix command `--check` prints under a failing
# check. `translations` has none: its `detail` already says what to do.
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

# Bound on the git calls of the journal: nothing may hang the inner loop.
_GIT_TIMEOUT_SECONDS = 15.0

# QS-276 review-fix NH1: bound the diff-cover subprocess too — a
# pathological hang there would break the same sub-15s inner-loop promise
# as any unbounded subprocess. diff-cover only parses an already-written
# coverage.xml + a git diff, so a generous cap is safe.
_DIFF_COVER_TIMEOUT_SECONDS = 60.0


def _impacted_tooling_available() -> bool:
    """Return True iff everything `--impacted` runs is importable: testmon, pytest-cov and diff-cover."""
    return _importable("testmon", "pytest_cov", "diff_cover")


def _testmon_available() -> bool:
    """Return True iff `testmon` is importable.

    Narrower probe than `_impacted_tooling_available` (QS-276 review-fix
    S2): `--seed-testmon` only runs `pytest --testmon` — it never invokes
    diff-cover — so the post-merge baseline refresh must not be blocked
    when diff-cover happens to be absent.
    """
    return _importable("testmon")


def _diff_base(handed: str | None) -> str | None:
    """The commit or ref `--impacted` compares with: `handed` (`SPH_BASE`), else `origin/$GITHUB_BASE_REF`, else
    `origin/main`; None when that ref shares no commit with `HEAD` here."""
    if handed:
        return handed
    ref = f"origin/{os.environ.get('GITHUB_BASE_REF', '').strip() or 'main'}"
    return ref if _run(["git", "merge-base", ref, "HEAD"]).returncode == 0 else None


# ---------------------------------------------------------------------------
# `--check`: the CI-mirrored checks that run no test
# ---------------------------------------------------------------------------

# The repo-root dependency pins (and the primary root config) matched by exact
# path in rule (c). These are the repo-root copies: a same-named file elsewhere
# is not a dependency pin and does not belong here. `pyproject.toml` is ALSO
# covered by rule (d)'s basename set (as an override-config basename), and is
# kept here explicitly as the primary root config so rule (c) stays a complete
# statement of the root pins on its own.
_CHEAP_TOOL_CONFIG_PATHS = frozenset({"pyproject.toml", "requirements.txt", "requirements_test.txt"})

# Basenames that, at the repo root or under a top-level directory of
# `LINT_TARGETS` (`_LINT_TOP_DIRS`), OVERRIDE the root ruff config and so can
# flip the CI verdict (QS-371 S2). Mypy reads only the config of the directory
# it runs in, so its two names over-trigger: one cheap run, accepted.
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
    # (d) a config basename that overrides the root config, at the repo root
    # (no `/`) or anywhere under a top-level directory. Ruff picks
    # the closest config walking up from each file, so a config anywhere in
    # those trees (not just in a target) can flip CI's verdict.
    basename = p.rsplit("/", 1)[-1]
    if basename in _CHEAP_TOOL_CONFIG_BASENAMES and ("/" not in p or p.startswith(_LINT_TOP_DIRS)):
        return True
    # (e) a root `*.py`/`*.pyi`: mypy resolves a bare-name import of a script
    # (the gate's tests' `import quality_gate`) from the repo root, so one can
    # shadow it.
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
# `scripts/`, `tests/`), derived so the trigger follows the targets: an override
# config anywhere under one of them moves the verdict, because ruff walks up
# from each file to the closest config.
_LINT_TOP_DIRS = tuple(sorted({t.split("/", 1)[0] + "/" for t in LINT_TARGETS}))
_LINT_TOP_INITS = frozenset(f"{d}__init__.{ext}" for d in _LINT_TOP_DIRS for ext in ("py", "pyi"))
# What rule (a) accepts under `LINT_TARGETS`: Python sources, their stubs,
# and the notebooks ruff checks by default.
_LINT_SUFFIXES = (".py", ".pyi", ".ipynb")


def _cheap_gate_names(paths: list[str]) -> list[str]:
    """The checks a change set can move, in `_CHEAP_GATE_ORDER`.

    Pure — no I/O. The rules, the canonical statement:

    - `ruff_format`, `ruff_lint` and `mypy`, always together, iff any path
      (a) is a `.py`/`.pyi`/`.ipynb` under `LINT_TARGETS` (the product and
      every factory Python file: `_in_lint_targets`), or (b) is the
      `__init__.py` or `__init__.pyi` directly in a top-level directory of
      `LINT_TARGETS` (`custom_components/`, `scripts/`, `tests/`), or (c) is
      exactly `pyproject.toml`, `requirements.txt` or `requirements_test.txt`,
      or (d) has a basename in
      `{pyproject.toml, ruff.toml, .ruff.toml, mypy.ini, .mypy.ini, setup.cfg}`
      at the repo root or anywhere under one of those top-level directories —
      such a file OVERRIDES the root ruff config, or (e) is a `.py`/`.pyi` at
      the repo root, which can shadow a script module that the gate's tests
      import by bare name.
    - `translations` iff any path is a generator input:
      `custom_components/quiet_solar/strings.json`, anything under
      `custom_components/quiet_solar/translations/`,
      `scripts/strings_from_homeassistant.json`,
      `scripts/generate_translations.py`, `scripts/generate-translations.sh`.
    """
    names: list[str] = []
    if any(_path_moves_tool_verdict(p) for p in paths):
        names.extend(("ruff_format", "ruff_lint", "mypy"))
    if any(p in _CHEAP_TRANSLATIONS_PATHS or p.startswith(_CHEAP_TRANSLATIONS_PREFIX) for p in paths):
        names.append("translations")
    return names


def _cheap_checks(paths: list[str]) -> list[str]:
    """Run the checks the changed `paths` call for; return the FAILED names.

    Names are ordered by `_CHEAP_GATE_ORDER`; `[]` means every selected check
    passed or none was selected. The check functions are looked up as module
    globals on every call, so a test's `patch.object` applies. Both ruff
    checks are read-only, so running them concurrently is safe. The only side
    effect beyond the tools themselves is `check_translations` regenerating a
    stale `en.json`. A failing tool's output is cut to its end: the line
    under it says how to get the whole.
    """
    names = _cheap_gate_names(paths)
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


# The tool each check needs, by the names of both forms of `--check`; translations needs none.
_CHECK_TOOLS = {"ruff_format": "ruff", "ruff_lint": "ruff", "lint": "ruff", "mypy": "mypy", "typecheck": "mypy"}


def check(paths: list[str] | None) -> int:
    """`--check`: the checks `paths` call for, or all of them when `paths` is None.

    0 when they pass; 2 when every check that failed lacks its tool; else 1:
    one of them ran, and failed. Without the paths it is the dumb path: every check runs whatever the
    earlier ones said, each with its whole output.
    """
    if paths is None:
        checks = (("lint", ci_lint), ("typecheck", ci_typecheck), ("translations", ci_translations))
        failed = [name for name, run in checks if run()]
        print(f"FAILED checks: {', '.join(failed)}" if failed else "All checks passed.", flush=True)
    else:
        failed = _cheap_checks(paths)
    if not failed:
        return 0
    tools = {_CHECK_TOOLS.get(name) for name in failed}
    needed = sorted(tool for tool in tools if tool is not None)
    if None in tools or any(_importable(tool) for tool in needed):
        return 1
    return _failure_code(*needed)


# ---------------------------------------------------------------------------
# What `--impacted` runs beside the testmon pass: the tests testmon cannot
# select
# ---------------------------------------------------------------------------

# What the gate's own tests read. The testmon pass leaves `tests/test_quality_gate.py`
# out (it is slow and covers no product line), so a change to any of these,
# or to a file under `_GATE_SOURCES_PREFIXES`, runs that file outright: the
# gate, the bricks and the release step, the CI workflows and the issue
# forms, the settings of the tools, what git ignores, and the files that must
# not name the gate.
_GATE_SOURCES = frozenset(
    {
        "scripts/quality_gate.py",
        "scripts/ci_reconcile_shards.py",
        "scripts/brick-python.sh",
        "scripts/release-step.py",
        "tests/test_quality_gate.py",
        "pytest.ini",
        "pyproject.toml",
        ".gitignore",
        ".claude/settings.json",
        "AGENTS.md",
        "CLAUDE.md",
    }
)
_GATE_SOURCES_PREFIXES = ("scripts/project/", ".github/")
_GATE_TESTS = "tests/test_quality_gate.py"
_UI_ASSETS_PREFIX = "custom_components/quiet_solar/ui/"
_UI_ASSETS_TESTS = "tests/test_dashboard_rendering.py"


# testmon's environment of the product's tests. A baseline seeded before QS-590 may also hold rows of `harness`, the
# harness tests' former environment: nothing reads them (QS-590 D13).
_PRODUCT_ENV = "default"


def _impacted_extra_test_paths(paths: list[str] | None) -> list[str]:
    """The test paths `--impacted` runs outright, because testmon cannot select them.

    testmon fingerprints `.py` files only, so a test that reads another kind
    of file is never selected when that file changes: a dashboard template
    or card resource under `ui/` → `tests/test_dashboard_rendering.py`.

    And one file the testmon pass ignores by path: a change to a file that
    the gate's own tests read → `tests/test_quality_gate.py`.

    `None` (unknown change set) selects everything: fail-closed.
    """
    if paths is None:
        return [_GATE_TESTS, _UI_ASSETS_TESTS]
    non_py = [p for p in paths if not p.endswith(".py")]
    extra: list[str] = []
    if any(p in _GATE_SOURCES or p.startswith(_GATE_SOURCES_PREFIXES) for p in paths):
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


def _impacted_extra_tests(paths: list[str] | None) -> bool:
    """Run the extra test paths, no coverage; False when they fail."""
    extra = _impacted_extra_test_paths(paths)
    if not extra:
        return True
    _emit("extra-tests", f"running {' '.join(extra)} (changed files testmon cannot follow)")
    result = check_pytest_files(extra)
    if result["passed"]:
        _emit("extra-tests", "PASS")
        return True
    _emit_failed_run("extra-tests", result)
    _emit("extra-tests", f"{_RERUN} {' '.join(extra)}")
    _emit("extra-tests", "FAIL")
    return False


def _with_extra_tests(rc: int, passed: bool) -> int:
    """Fold the extra tests' verdict into the tail's exit code.

    Their failure turns a 0 into 1, and is the LAST line of the output, so
    it is not lost above the testmon output or after the non-`.py` exit's
    PASS line.
    """
    if passed:
        return rc
    _emit("impacted", "FAIL (the extra tests failed)" if rc == 0 else "note: the extra tests also failed")
    return 1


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
        # QS-290 (S-5): `console_output_style=count` prints `[current/total]` instead of
        # `[NN%]` so `_stream_pytest` can read the SELECTED-test denominator off
        # the run itself. This replaced a whole-tree `--collect-only` subprocess
        # that cost ~30% of the whole zero-work gate AND produced the wrong
        # number for this path (`done (0/6912)` — the tree, not the selection).
        "-q",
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
        *_DIFF_COVER_CMD,
        str(COVERAGE_XML),
        f"--compare-branch={base}",
        "--include-untracked",
        "--fail-under=100",
    ]


# QS-276 review-fix NH2 (#03): single source of truth for the reseed command.
_SEED_TESTMON_CMD = "python scripts/quality_gate.py --seed-testmon"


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
    # QS-547 D12: an older file may also hold the harness's former environment
    # (QS-590 D13); only rows of the product's make the product pass select
    # against it.
    return _testmon_env_seeded(TESTMON_DATA, _PRODUCT_ENV)


def _run_impacted_pass(base: str | None) -> tuple[str, bool]:
    """Run ONE testmon-selected pass against `base`; return `(verdict, ran_select_all)`.

    Pipeline: reset accumulated coverage iff the baseline is absent (so the pass
    starts clean) → testmon-selected tests under `--cov` (writes coverage.xml) →
    diff-cover --fail-under=100 on the changed lines, skipped with no `base`
    (None). Factored out of
    `check_impacted` (QS-283 A4) so the self-heal retry can re-run the SAME pass
    against the same base, with no second tooling probe.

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
    # QS-547 D12: a file holding no product rows (an older one may hold the
    # harness's former rows, QS-590 D13) select-alls too. One that cannot be read, or has a non-empty `-wal`, keeps today's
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
    _emit("impacted", f"selecting impacted tests (testmon) vs base {base or 'unknown'}")
    # QS-290 (S-5): spawn NO collect-only probe. testmon's selection size is
    # unknowable before the run, so the denominator is learned from the pass's
    # own `[N/M]` progress suffix instead.
    result = _stream_pytest(_build_testmon_cmd(), total_tests=_LEARN_FROM_STREAM)
    if not result["passed"]:
        # QS-569 review F-005: pytest's output first, as the extra tests print
        # it: a run that writes no short summary (a conftest that cannot be
        # imported) has nothing else to say why.
        _emit_failed_run("impacted", result)
        _emit("impacted", f"{_RERUN} <the failing ones>")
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

    if base is None:
        _emit("impacted", "PASS (selected tests passed; the coverage of the changed lines was not checked)")
        return _IMPACTED_PASS, ran_select_all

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


def check_impacted(changes: _ChangeSet) -> int:
    """Run `--impacted` on the change set `changes`; return the process exit code.

    Pipeline: tooling probe → orphan-shard hygiene → testmon DB hygiene →
    extra tests (the ones testmon cannot select,
    `_impacted_extra_test_paths`) → non-`.py` early exit → one
    `_run_impacted_pass` → (on an incremental changed-line FAIL) exactly one
    self-heal rebuild + retry. Everything from the early exit on lives in
    `_check_impacted_tail`; its exit code is folded with the extra tests'
    verdict by `_with_extra_tests`. The extra tests run BEFORE the early
    exit, so a change set with no `.py` file can still fail; neither stops
    the other. The checks that run no test are `--check`'s.

    Exit codes: 0 pass · 1 selected-test or extra-test failure OR
    diff-coverage <100% · 2 testmon / pytest-cov / diff-cover not importable. With no
    base to compare with, the selected tests run all the same, and only the
    coverage of the changed lines is skipped, with a warning (QS-616 D10).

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
        _emit("impacted", "pytest-testmon / pytest-cov / diff-cover not importable — install requirements_test.txt")
        return 2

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

    extra = _impacted_extra_tests(changes.paths)
    rc = _check_impacted_tail(changes, was_incremental=was_incremental)
    return _with_extra_tests(rc, extra)


def _check_impacted_tail(changes: _ChangeSet, *, was_incremental: bool) -> int:
    """`check_impacted` after the extra tests.

    The warm-baseline non-`.py` early exit, one `_run_impacted_pass` and the
    self-heal retry.
    """
    # A change set with no `.py` file at all makes the testmon pass
    # structurally vacuous — testmon fingerprints only `.py`, so it could
    # never select a test, and diff-cover has no Python lines to score. Exit
    # before the pytest spawn and the diff-cover spawn.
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
        if changes.paths is not None and not any(p.endswith(".py") for p in changes.paths):
            _emit("impacted", "PASS (no Python files changed - no test to select, no line to cover)")
            return 0

    base = _diff_base(changes.base)
    if base is None:
        _emit("impacted", "warning: no base to compare with — the coverage of the changed lines is not checked")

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
    res = _run(["git", "rev-parse", "--git-common-dir"], timeout=_GIT_TIMEOUT_SECONDS)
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
            "branch": _run(["git", "branch", "--show-current"], timeout=_GIT_TIMEOUT_SECONDS).stdout.strip(),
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
    `default`; any other environment is ignored (QS-590 D13). Its main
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


def _read_seed_marker() -> dict | None:
    """The seed marker `SEED_STATUS` (read at call time), or None when it is missing, unreadable or not a JSON
    object."""
    try:
        marker = json.loads(SEED_STATUS.read_text(encoding="utf-8"))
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


def _finish_seed(token: str, problem: str | None, **fields: object) -> bool:
    """End the seed `token`: swap `SEED_SIDE` in when `problem` is None, or nothing; write the completion marker.

    `problem` is why there is no baseline, or None. The marker's `finished`
    is stamped here, after the swap. Under the seed lock, and only while the
    marker still carries `token`: a seed that was preempted touches nothing,
    since the marker and the side file belong to the seed that replaced it.
    `SEED_SIDE` is removed when it is not installed. Returns True when the
    baseline was replaced.
    """
    with _seed_lock() as locked:
        marker = _read_seed_marker()
        if marker is None or marker.get("token") != token:
            return False
        if problem is None and not locked:
            problem = "the seed lock is held"
        if problem is None:
            try:
                if SEED_SIDE.is_file():
                    _fold_wal(SEED_SIDE)
                problem = _baseline_problem(SEED_SIDE)
                if problem is None:
                    _install_baseline(SEED_SIDE)
            except (OSError, sqlite3.Error) as exc:
                problem = f"the new baseline could not be installed: {exc}"
        if problem is not None:
            _remove_db(SEED_SIDE)
        finished = time.time()
        if problem is None:
            _write_seed_status(_SEED_STATE_OK, token=token, **fields, finished=finished)
            return True
        _write_seed_status(_SEED_STATE_INCOMPLETE, token=token, problem=problem, **fields, finished=finished)
        return False


def seed_testmon(detached: bool = False) -> int:
    """Build a fresh testmon baseline and swap it in; no coverage, no verdict.

    The product's tests run under `pytest --testmon`, env `default`, writing
    `SEED_SIDE`. `.testmondata` is replaced only when the run left a usable
    baseline: a failing test still gives one (pytest exit 1); a collection
    error or a crash (exit 2 and above) does not, and the previous baseline
    stays. The harness's tests have no baseline: their change-set run selects
    without testmon (QS-590 D2).

    testmon is pointed at the side file by `TESTMON_DATAFILE`, set to the
    file's name and not to its absolute path. testmon resolves it against
    pytest's root directory, and the tests that run a nested `pytest
    --testmon` in a scratch directory inherit the variable: a name sends
    their data to their own directory, an absolute path would send it into
    the baseline being built.

    A seed claims the marker and kills a seed still running here (`detached`
    puts this one in its own process group, so that the next can do the
    same). The lock is held for the claim and for the fold and swap; the
    pytest run happens outside it, under the marker's token.

    Returns 0 when the baseline was replaced, 1 when it was left as it was,
    3 when testmon is not importable.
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
    _emit("seed-testmon", f"building the next baseline in {SEED_SIDE.name} (pytest --testmon)")
    result = _stream_pytest(_build_seed_testmon_cmd(), env={"TESTMON_DATAFILE": SEED_SIDE.name})
    rc = result.get("returncode", 0)
    problem = f"pytest exited {rc} (collection error or crash)" if rc >= 2 else None
    replaced = _finish_seed(token, problem, started=started, returncode=rc)
    if not replaced:
        marker = _read_seed_marker() or {}
        why = marker.get("problem") if marker.get("token") == token else "another seed took over"
        _emit("seed-testmon", f"{TESTMON_DATA.name} left as it was: {why}")
        return 1
    _emit("seed-testmon", f"{TESTMON_DATA.name} replaced")
    return 0


def _build_seed_testmon_cmd() -> list[str]:
    """The seed's product pytest argv: the whole suite but the harness tests under `--testmon`, in parallel when xdist is there.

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
    problem = _adopt(source)
    if problem is None:
        _emit("adopt-testmon", f"{TESTMON_DATA.name} replaced by a copy of {source}")
        return 0
    _emit("adopt-testmon", f"{TESTMON_DATA.name} left as it was: {problem}")
    return 1


def _adopt(source: Path) -> str | None:
    """`adopt_testmon` without its line: `None` when the baseline was replaced, else why it was not."""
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
    return problem


# The log of the detached seed `--after-merge` starts, in the main checkout.
SEED_LOG = REPO_ROOT / ".testmondata.seed.log"


def _tree(where: Path) -> str | None:
    """The tree of `HEAD` in the checkout `where`, or None."""
    result = _run(["git", "-C", str(where), "rev-parse", "HEAD^{tree}"])
    tree = result.stdout.strip()
    return tree if result.returncode == 0 and tree else None


def _launch_detached(cmd: list[str], cwd: Path, log: Path) -> None:
    """Start `cmd` in its own session, its output in `log`; it outlives this process."""
    with open(log, "w", encoding="utf-8") as out:
        subprocess.Popen(
            cmd, cwd=str(cwd), stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True
        )


def after_merge(worktree: Path) -> int:
    """`--after-merge`: give the main checkout (this checkout) a testmon baseline for its new head.

    finish-task runs it in the main checkout after it merged the task whose
    worktree is `worktree` and fast-forwarded main. When main's tree is the
    worktree's and the worktree has a `.testmondata`, that baseline describes
    main: it is copied (`--adopt-testmon`). Otherwise, or when the copy is
    refused, a seed is started on main, detached (`--seed-testmon
    --detached`, its output in `.testmondata.seed.log`): it builds beside the
    current baseline and replaces it at the end, so nobody waits for it.

    Prints one line on stdout. Returns 0, or 1 when the seed could not start.
    """
    source = worktree / ".testmondata"
    main_tree = _tree(REPO_ROOT)
    if main_tree is None or main_tree != _tree(worktree):
        why = (
            "the main checkout's tree is not the worktree's "
            "(something else was merged, or the worktree is not at the PR head)"
        )
    elif not source.is_file():
        why = "the worktree has no testmon baseline"
    else:
        problem = _adopt(source)
        if problem is None:
            print("Testmon baseline of main: copied from the worktree (main's tree is the worktree's).")
            return 0
        why = f"the worktree's baseline was not copied ([adopt-testmon] {TESTMON_DATA.name} left as it was: {problem})"
    try:
        _launch_detached(
            [sys.executable, str(Path(__file__).resolve()), "--seed-testmon", "--detached"], REPO_ROOT, SEED_LOG
        )
    except OSError as exc:
        print(f"Warning: the testmon baseline of main was not refreshed: {why}, and the seed did not start ({exc}).")
        return 1
    print(
        f"Testmon baseline of main: {why}; a seed rebuilds it in the background (log: {SEED_LOG}). "
        "The current baseline serves until it ends."
    )
    return 0


# ---------------------------------------------------------------------------
# The dumb path: the CI jobs (`--ci <job>`), `--test-all`, and `--check` without the changed paths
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

CI_JOBS = ("lint", "typecheck", "shard", "aggregate")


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
        # With no recorded durations, this deals the tests out one by one, in the
        # order of their names, so the slow ones spread by themselves. A durations
        # file would have to be refreshed by hand, for a few seconds.
        "--splitting-algorithm",
        "least_duration",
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


def full_suite() -> int:
    """`--test-all`: the whole suite in one pytest run, at 100% coverage; 0, or `_failure_code`."""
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
    if _step("tests", cmd, _suite_env()) == 0:
        return 0
    print(f"[tests] {_RERUN} <the failing ones>", flush=True)
    return _failure_code("pytest", "xdist", "pytest_cov")


def run_ci_job(job: str, *, shard: int | None, artifacts: Path) -> int:
    """Dispatch `--ci <job>`."""
    if job == "lint":
        return ci_lint()
    if job == "typecheck":
        return ci_typecheck()
    if job == "shard":
        assert shard is not None
        return ci_shard(shard, artifacts)
    return ci_aggregate(artifacts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quiet Solar's quality gate: its checks and its tests, one mode per call."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Ruff, mypy and translations, no test: the checks the changed paths (SPH_CHANGED_FILES) "
            "call for, or all of them when they are unknown."
        ),
    )
    parser.add_argument("--test-all", action="store_true", help="The whole suite in one pytest run, at 100%% coverage.")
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
            "The tests the change set can affect (testmon, and the ones it cannot see), "
            "and diff-cover --fail-under=100 on the changed lines."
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
        "--after-merge",
        default=None,
        metavar="WORKTREE",
        help=(
            "In the main checkout, after the merge of the task whose worktree is WORKTREE: adopt the "
            "worktree's testmon baseline when main's tree is the worktree's, else start a detached seed."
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

    # Exactly one mode: combined, the dispatch order below would silently drop one.
    modes = {
        "--check": args.check,
        "--quick": args.quick,
        "--impacted": args.impacted,
        "--test-all": args.test_all,
        "--ci": args.ci,
        "--after-merge": args.after_merge is not None,
        "--seed-testmon": args.seed_testmon,
        "--adopt-testmon": args.adopt_testmon is not None,
    }
    given = [mode for mode, value in modes.items() if value]
    if len(given) > 1:
        parser.error(f"you cannot combine {' with '.join(given)}")
    if not given:
        parser.error(f"one mode is required: {', '.join(modes)}")
    if args.ci == "shard":
        if args.shard is None or not 1 <= args.shard <= CI_SPLITS:
            parser.error(f"--ci shard requires --shard N, 1 to {CI_SPLITS}")
    elif args.shard is not None:
        parser.error("--shard is only valid with --ci shard")
    if args.artifacts is not None and args.ci not in ("shard", "aggregate"):
        parser.error("--artifacts is only valid with --ci shard or --ci aggregate")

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
            if resolved.is_relative_to(REPO_ROOT / HARNESS_TESTS):
                parser.error(f"--quick path is a test of the harness, which runs it itself: {raw}")
            # A node id is judged by its file. pytest would exit 4, which reads as a failing test.
            if not (REPO_ROOT / raw.partition("::")[0]).exists():
                parser.error(f"--quick path does not exist: {raw}")

    changes = _take_change_set()
    if args.check:
        sys.exit(check(changes.paths))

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
        if result["passed"]:
            sys.exit(0)
        print(f"{_RERUN} <the failing ones>", flush=True)
        sys.exit(_failure_code("pytest"))

    if args.after_merge is not None:
        sys.exit(after_merge(Path(args.after_merge)))

    if args.impacted:
        sys.exit(check_impacted(changes))

    if args.seed_testmon:
        sys.exit(seed_testmon(detached=args.detached))

    if args.adopt_testmon is not None:
        sys.exit(adopt_testmon(Path(args.adopt_testmon)))

    if args.test_all:
        sys.exit(full_suite())

    if args.ci:
        artifacts = Path(args.artifacts).resolve() if args.artifacts else REPO_ROOT
        sys.exit(run_ci_job(args.ci, shard=args.shard, artifacts=artifacts))


if __name__ == "__main__":
    main()

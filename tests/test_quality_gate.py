"""Tests for quality_gate.py."""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from tests.qs.conftest import write_settings

# Add scripts/qs to path so we can import quality_gate
SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts" / "qs"
sys.path.insert(0, str(SCRIPTS_DIR))

import quality_gate
import targets

QG_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "quality_gate"


# --- Helpers ---


_DEFAULT_EARLY_EXIT_PATHS = ["custom_components/quiet_solar/home_model/load.py"]

# QS-332: the REAL issue resolver, captured at import time — the autouse
# `_lane_check_isolated` fixture below patches the module attribute for
# every test, so `TestResolveLaneIssue` calls this reference instead.
_REAL_RESOLVE_LANE_ISSUE = quality_gate._resolve_lane_issue


@pytest.fixture(autouse=True)
def _lane_check_isolated(tmp_path_factory: pytest.TempPathFactory):
    """QS-332 existing-test audit: keep every test in this module
    network-free. The lane check `check_impacted()` and `main()` now run
    would otherwise resolve THIS repo's real `QS_<N>` branch and issue a
    real `gh issue view` (or write the real label cache). Stub the issue
    resolution to "not a task branch" (silent skip) by default; lane
    tests re-patch `_resolve_lane_issue` inside their own bodies (a
    nested `patch.object` cleanly overrides this one). The cache file is
    pointed at a tmp dir so no test touches the repo's real
    `.lane_check_cache`.
    """
    root = tmp_path_factory.mktemp("lane")
    with (
        patch.object(quality_gate, "_resolve_lane_issue", return_value=None),
        patch.object(quality_gate, "LANE_CACHE_FILE", root / ".lane_check_cache"),
    ):
        yield


# QS-371: the REAL cheap-check step, captured at import time — the autouse
# `_cheap_checks_isolated` fixture below stubs the module attribute for every
# test, so `TestImpactedCheapChecks` calls (or re-patches with) this reference.
_REAL_IMPACTED_CHEAP_CHECKS = quality_gate._impacted_cheap_checks
_REAL_IMPACTED_DOC_DRIFT = quality_gate._impacted_doc_drift
_REAL_IMPACTED_EXTRA_TESTS = quality_gate._impacted_extra_tests
# QS-547 R4-22: no `check_impacted` test starts a real harness run, nor reads the developer's real seed marker.
_REAL_IMPACTED_HARNESS = quality_gate._impacted_harness


@pytest.fixture(autouse=True)
def _cheap_checks_isolated():
    """QS-371 existing-test audit: `check_impacted()` now runs the CI-mirrored
    cheap checks (ruff / mypy / translations) on a triggering change set. The
    many `check_impacted` tests in this module patch `_run` wholesale (and
    assert it is never called) or would otherwise spawn a real mypy — stub the
    step to "all passed" by default. `TestImpactedCheapChecks` re-patches it.
    """
    with (
        patch.object(quality_gate, "_impacted_cheap_checks", return_value=[]),
        patch.object(quality_gate, "_impacted_doc_drift", return_value=[]),
        patch.object(quality_gate, "_impacted_extra_tests", return_value=[]),
        patch.object(quality_gate, "_impacted_harness", return_value=[]),
    ):
        yield


_REAL_GATE_JOURNAL = quality_gate._gate_journal

# QS-540: the REAL base resolution, captured at import time — the autouse `_gate_base_isolated` fixture below pins
# the module attribute to `main`, so `TestGateBase` calls this reference instead.
_REAL_GATE_BASE = quality_gate._gate_base


@pytest.fixture(autouse=True)
def _gate_base_isolated(monkeypatch: pytest.MonkeyPatch):
    """QS-540 D15: every test runs on the base `main`, whatever the environment (`GITHUB_BASE_REF` set by CI or by
    hand) and the checkout's branch say; the memos of the base and of the issue's labels start empty."""
    monkeypatch.delenv("GITHUB_BASE_REF", raising=False)
    monkeypatch.setattr(quality_gate, "_GATE_BASE", None)
    monkeypatch.setattr(quality_gate, "_LANE_LABELS", {})
    monkeypatch.setattr(quality_gate, "_gate_base", lambda: "main")


@pytest.fixture(autouse=True)
def _baseline_isolated(tmp_path_factory: pytest.TempPathFactory):
    """No test reaches the checkout's own baseline, seed marker, coverage data or gate journal.

    These tests also run inside a real seed and inside coverage runs: a
    mocked seed or self-heal working on the real paths would delete or
    replace the files of the very run it is part of.
    """
    root = tmp_path_factory.mktemp("baseline")
    with (
        patch.object(quality_gate, "TESTMON_DATA", root / ".testmondata"),
        patch.object(quality_gate, "SEED_SIDE", root / ".testmondata.next"),
        patch.object(quality_gate, "SEED_STATUS", root / ".testmondata.seed-status"),
        patch.object(quality_gate, "COVERAGE_DATA", root / ".coverage"),
        patch.object(quality_gate, "_gate_journal", return_value=root / "qs-gate-journal.jsonl"),
    ):
        yield


# A real sentinel object, so the default is not a
# `str` masquerading as a `list[str] | None` behind a blanket `type: ignore`.
# `None` cannot be the default here — it is a MEANINGFUL value (git failed →
# unknown → no early exit) that several tests pass deliberately.
_KEEP_PY = object()


def _patch_early_exit(paths: list[str] | None | object = _KEEP_PY):
    """Patch QS-290's non-`.py` early-exit seam in `check_impacted`.

    The seam (`_impacted_early_exit_paths`) is deliberately zero-arg and total:
    ONE patch here silences EVERY git call at that seat. Every
    `check_impacted` test must patch it, because the default working-tree state
    is not controllable from a unit test — a genuinely non-`.py` tree would make
    the exit fire and turn assertions about the downstream pipeline into
    vacuous greens (or env-dependent failures).

    Default (the `_KEEP_PY` sentinel): a single `.py` path, so the exit provably
    does NOT fire.
    """
    resolved = _DEFAULT_EARLY_EXIT_PATHS if paths is _KEEP_PY else paths
    return patch.object(quality_gate, "_change_set", return_value=resolved)


# --- result output ---


class TestMainOutput:
    """`_output_results`, which prints the `--quick` verdict."""

    def test_stderr_only_failure_shown_in_text_output(self, capsys: pytest.CaptureFixture[str]) -> None:
        """QS-371 (S5): a failure with empty `detail` but non-empty `stderr`
        (broken config, missing tool) shows the stderr in human-readable mode,
        not a bare `[FAIL] <gate>`."""
        results = [
            {"name": "ruff_lint", "passed": False, "detail": "", "stderr": "pyproject.toml: invalid"},
        ]
        quality_gate._output_results(results, all_passed=False)
        out = capsys.readouterr().out
        assert "[FAIL] ruff_lint" in out
        assert "pyproject.toml: invalid" in out

    def test_detail_and_stderr_both_shown_detail_first(self, capsys: pytest.CaptureFixture[str]) -> None:
        """QS-371 (R2): when a failure carries BOTH detail and stderr (e.g. the
        generator's "see stderr below", or ruff/mypy with both streams), both
        appear and detail comes before stderr — not just the first non-empty."""
        results = [
            {
                "name": "translations",
                "passed": False,
                "detail": "generate-translations.sh exited 1 — see stderr below",
                "stderr": "ERROR: missing reference [%key:x%]",
            },
        ]
        quality_gate._output_results(results, all_passed=False)
        out = capsys.readouterr().out
        assert "see stderr below" in out
        assert "ERROR: missing reference [%key:x%]" in out
        assert out.index("see stderr below") < out.index("ERROR: missing reference")


# --- T2: concurrent cheap gates, pytest serialized last (AC3) ---


class TestGateOutputPrefix:
    """Every gate line is prefixed once with its gate name."""

    def test_emit_writes_to_stderr_with_prefix(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """_emit(name, line) writes `[<name>] <line>\\n` to stderr."""
        quality_gate._emit("mypy", "running")
        err = capsys.readouterr().err
        assert err == "[mypy] running\n"

    def test_existing_gates_have_no_self_prefix(self) -> None:
        """Cheap gates no longer write the legacy `  <gate>:` self-prefix to stderr."""
        fake_result = MagicMock()
        fake_result.returncode = 0
        fake_result.stdout = ""
        fake_result.stderr = ""

        with (
            patch.object(quality_gate, "_run", return_value=fake_result),
            patch("sys.stderr", new_callable=io.StringIO) as fake_err,
        ):
            quality_gate.check_ruff_lint()

        captured = fake_err.getvalue()
        # Old self-prefix was "  ruff lint: running..." with two-space indent
        assert "  ruff lint:" not in captured
        # New format uses [ruff_lint] prefix
        assert "[ruff_lint]" in captured


# --- T3: output-mode-agnostic progress parser (AC5) ---


class TestStreamPytestParser:
    """Tests for _parse_pytest_output against captured fixtures."""

    def test_parse_seq_q(self) -> None:
        text = (QG_FIXTURES_DIR / "seq_q_pass.txt").read_text()
        counts = quality_gate._parse_pytest_output(text)
        assert counts["passed"] == 21
        assert counts["failed"] == 0
        assert counts["errors"] == 0

    def test_parse_seq_q_cov(self) -> None:
        text = (QG_FIXTURES_DIR / "seq_q_cov_pass.txt").read_text()
        counts = quality_gate._parse_pytest_output(text)
        assert counts["passed"] == 21
        assert counts["failed"] == 0
        assert counts["errors"] == 0

    def test_parse_xdist_q(self) -> None:
        text = (QG_FIXTURES_DIR / "xdist_q_pass.txt").read_text()
        counts = quality_gate._parse_pytest_output(text)
        assert counts["passed"] == 21
        assert counts["failed"] == 0
        assert counts["errors"] == 0

    def test_parse_with_failures(self) -> None:
        text = (QG_FIXTURES_DIR / "with_failures.txt").read_text()
        counts = quality_gate._parse_pytest_output(text)
        assert counts["failed"] == 3
        # Summary line is authoritative: "3 failed, 18 passed"
        assert counts["passed"] == 18

    def test_parse_with_xdist_worker_prefix(self) -> None:
        """Lines like `[gw0] ...` are stripped before progress parsing."""
        text = "[gw0] .....\n[gw1] .....\n10 passed in 0.50s\n"
        counts = quality_gate._parse_pytest_output(text)
        assert counts["passed"] == 10


# --- T4: pytest.ini regression guard ---


class TestPytestIniRegression:
    """Regression guard for pytest.ini's --cov-report config."""

    def test_pytest_ini_has_no_html_default(self) -> None:
        """The pytest.ini default addopts must not include --cov-report=html."""
        repo_root = Path(__file__).resolve().parent.parent
        pytest_ini = (repo_root / "pytest.ini").read_text()
        assert "--cov-report=html" not in pytest_ini


# --- B1: requirements_test.txt includes pytest-xdist ---


class TestRequirementsTestDeps:
    """Regression guard for requirements_test.txt."""

    def test_pytest_xdist_declared(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        reqs = (repo_root / "requirements_test.txt").read_text()
        assert "pytest-xdist" in reqs


# --- Review-fix #01 M2: _has_xdist probes VENV_PYTHON, not orchestrator ---


class TestHasXdistProbe:
    """Tests for M2: _has_xdist must probe the venv interpreter, not the
    orchestrator process (the two can be different Pythons).
    """

    def test_has_xdist_probes_venv_python(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """_has_xdist invokes VENV_PYTHON via subprocess to check for xdist."""
        monkeypatch.setattr(quality_gate, "_HAS_XDIST_CACHE", None)
        captured_cmds: list[list[str]] = []

        def fake_run(cmd, cwd=None):  # type: ignore[no-untyped-def]
            captured_cmds.append(list(cmd))
            r = MagicMock()
            r.returncode = 0
            return r

        with patch.object(quality_gate, "_run", side_effect=fake_run):
            quality_gate._has_xdist()

        assert captured_cmds, "expected at least one _run call from _has_xdist"
        cmd = captured_cmds[0]
        assert cmd[0] == quality_gate.VENV_PYTHON
        assert cmd[1] == "-c"
        # The probe body uses find_spec to check for xdist
        assert "find_spec" in cmd[2]
        assert "xdist" in cmd[2]

    def test_has_xdist_true_when_venv_returns_zero(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(quality_gate, "_HAS_XDIST_CACHE", None)
        r = MagicMock()
        r.returncode = 0
        with patch.object(quality_gate, "_run", return_value=r):
            assert quality_gate._has_xdist() is True

    def test_has_xdist_false_when_venv_returns_nonzero(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(quality_gate, "_HAS_XDIST_CACHE", None)
        r = MagicMock()
        r.returncode = 1
        with patch.object(quality_gate, "_run", return_value=r):
            assert quality_gate._has_xdist() is False

    def test_has_xdist_caches_result(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Repeated calls reuse the cached probe result — no second subprocess."""
        monkeypatch.setattr(quality_gate, "_HAS_XDIST_CACHE", None)
        call_count = 0

        def fake_run(cmd, cwd=None):  # type: ignore[no-untyped-def]
            nonlocal call_count
            call_count += 1
            r = MagicMock()
            r.returncode = 0
            return r

        with patch.object(quality_gate, "_run", side_effect=fake_run):
            quality_gate._has_xdist()
            quality_gate._has_xdist()
            quality_gate._has_xdist()

        assert call_count == 1, f"expected 1 probe call, got {call_count}"


# --- Review-fix #01 S2 + S3: parser handles xfailed/xpassed/skipped + anchoring ---


class TestParserExtendedCounts:
    """Tests for S2: _parse_pytest_output tracks skipped/xfailed/xpassed.
    Tests for S3: parser only treats lines containing "in <duration>s" as summaries.
    """

    def test_parse_with_skips_and_xfailed(self) -> None:
        """Fixture has 3 passed, 2 skipped, 1 xfailed in summary."""
        text = (QG_FIXTURES_DIR / "seq_q_with_skips.txt").read_text()
        counts = quality_gate._parse_pytest_output(text)
        assert counts["passed"] == 3
        assert counts["skipped"] == 2
        assert counts["xfailed"] == 1
        final_total = (
            counts["passed"]
            + counts["failed"]
            + counts["errors"]
            + counts["skipped"]
            + counts["xfailed"]
            + counts["xpassed"]
        )
        assert final_total == 6

    def test_parse_with_xpassed(self) -> None:
        """Synthetic summary with `xpassed` — must be tracked separately."""
        text = "....                                                                     [100%]\n4 passed, 2 xpassed in 0.10s\n"
        counts = quality_gate._parse_pytest_output(text)
        assert counts["passed"] == 4
        assert counts["xpassed"] == 2

    def test_parser_ignores_non_summary_lines_with_passed_word(self) -> None:
        """S3: only lines containing "in <duration>s" qualify as summaries.

        A noise line like "5 passed checks remaining" looks like a pytest summary
        on a superficial regex match but lacks the timing token. The authoritative
        summary line ("10 passed, 0 failed in 1.23s") wins.
        """
        text = "5 passed checks remaining\n10 passed, 0 failed in 1.23s\n"
        counts = quality_gate._parse_pytest_output(text)
        assert counts["passed"] == 10, f"parser misread non-summary line as summary; got passed={counts['passed']}"


# --- QS-183 T6: --quick fast-iteration mode ---


class TestQuickMode:
    """Tests for `--quick PATH [PATH ...]` (QS-183 Category B).

    `--quick` runs `pytest` on the cited paths with xdist + sysmon, and
    skips every other gate (ruff / mypy / translations / coverage /
    scope detection).
    """

    @pytest.mark.parametrize(
        "argv_paths",
        [
            ["tests/test_foo.py"],
            ["tests/test_foo.py", "tests/test_bar.py"],
            ["tests/ha_tests"],
            ["tests/test_foo.py", "tests/ha_tests"],
        ],
        ids=["single-file", "multi-file", "directory", "mixed-file-and-dir"],
    )
    def test_quick_invokes_check_pytest_files_with_paths(
        self,
        argv_paths: list[str],
    ) -> None:
        """`--quick` forwards positional paths to `check_pytest_files` unchanged."""
        pytest_result = {"name": "pytest", "passed": True, "detail": ""}

        with (
            patch(
                "sys.argv",
                ["quality_gate.py", "--quick", *argv_paths],
            ),
            patch.object(
                quality_gate,
                "check_pytest_files",
                return_value=pytest_result,
            ) as mock_pytest_files,
            pytest.raises(SystemExit) as exc_info,
        ):
            quality_gate.main()

        assert exc_info.value.code == 0
        mock_pytest_files.assert_called_once_with(argv_paths)

    def test_quick_skips_everything_else(self, tmp_path: Path) -> None:
        """`--quick` does not call any other gate or scope helper."""
        pytest_result = {"name": "pytest", "passed": True, "detail": ""}

        with (
            patch("sys.argv", ["quality_gate.py", "--quick", "tests/test_foo.py"]),
            patch.object(quality_gate, "check_ruff_lint") as mock_ruff_lint,
            patch.object(quality_gate, "check_ruff_format") as mock_ruff_format,
            patch.object(quality_gate, "check_mypy") as mock_mypy,
            patch.object(quality_gate, "check_translations") as mock_trans,
            patch.object(quality_gate, "full_suite") as mock_full_pytest,
            patch.object(quality_gate, "full_run") as mock_detect_scope,
            patch.object(
                quality_gate,
                "check_pytest_files",
                return_value=pytest_result,
            ),
            pytest.raises(SystemExit),
        ):
            quality_gate.main()

        # None of the skipped helpers may have been called.
        for mock in (
            mock_ruff_lint,
            mock_ruff_format,
            mock_mypy,
            mock_trans,
            mock_full_pytest,
            mock_detect_scope,
        ):
            mock.assert_not_called()

    @pytest.mark.parametrize(
        ("pytest_passed", "expected_exit"),
        [(True, 0), (False, 1)],
        ids=["pass→0", "fail→1"],
    )
    def test_quick_exit_code_propagates(
        self,
        pytest_passed: bool,
        expected_exit: int,
    ) -> None:
        """`--quick` exits 0 iff the underlying pytest passes, 1 otherwise."""
        result = {"name": "pytest", "passed": pytest_passed, "detail": ""}
        with (
            patch("sys.argv", ["quality_gate.py", "--quick", "tests/test_foo.py"]),
            patch.object(quality_gate, "check_pytest_files", return_value=result),
            pytest.raises(SystemExit) as exc_info,
        ):
            quality_gate.main()
        assert exc_info.value.code == expected_exit

    def test_quick_emits_banner(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """`--quick` prints a `[quick] running ...` banner to stderr.

        The xdist half of the banner is environment-dependent (see the two
        tests below), so this pins the environment explicitly rather than
        inheriting it. Without that, the test passes locally — where the venv
        has xdist — and fails on CI, which has no venv at all and so correctly
        prints `single-process`.
        """
        result = {"name": "pytest", "passed": True, "detail": ""}
        with (
            patch(
                "sys.argv",
                ["quality_gate.py", "--quick", "tests/test_foo.py", "tests/ha_tests"],
            ),
            patch.object(quality_gate, "_has_xdist", return_value=True),
            patch.object(quality_gate, "check_pytest_files", return_value=result),
            pytest.raises(SystemExit),
        ):
            quality_gate.main()
        err = capsys.readouterr().err
        assert err.startswith("[quick] running "), f"banner missing/wrong: {err!r}"
        # QS-290 (S-1): xdist is now conditional on the small-run threshold, so
        # the banner must not promise it unconditionally.
        assert "xdist + sysmon" not in err, f"banner still claims unconditional xdist: {err!r}"
        assert f"xdist above {quality_gate._SERIAL_MAX_TESTS} tests" in err, f"banner missing threshold: {err!r}"

    def test_quick_banner_does_not_promise_xdist_when_unavailable(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """The banner does not promise xdist when xdist is absent."""
        result = {"name": "pytest", "passed": True, "detail": ""}
        with (
            patch("sys.argv", ["quality_gate.py", "--quick", "tests/test_foo.py"]),
            patch.object(quality_gate, "_has_xdist", return_value=False),
            patch.object(quality_gate, "check_pytest_files", return_value=result),
            pytest.raises(SystemExit),
        ):
            quality_gate.main()
        err = capsys.readouterr().err
        assert err.startswith("[quick] running "), err
        assert "xdist" not in err, err
        assert "single-process" in err, err

    def test_quick_rejects_empty_args(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """`--quick` with no paths fails at argparse layer (exit 2)."""
        with (
            patch("sys.argv", ["quality_gate.py", "--quick"]),
            pytest.raises(SystemExit) as exc_info,
        ):
            quality_gate.main()
        assert exc_info.value.code == 2
        err = capsys.readouterr().err
        assert "--quick" in err, f"argparse error must name --quick: {err!r}"

    @pytest.mark.parametrize(
        ("workers_value", "expected_in_cmd"),
        [("auto", True), ("4", True), (None, False)],
        ids=["auto", "fixed-count", "serial"],
    )
    def test_check_pytest_files_uses_workers_when_resolver_returns_value(
        self,
        workers_value: str | None,
        expected_in_cmd: bool,
    ) -> None:
        """`check_pytest_files` adds `-n <workers>` iff `_pytest_workers()` returns one.

        QS-290: the collected count is pinned ABOVE `_SERIAL_MAX_TESTS` so the
        serial fast path cannot demote the `auto`/`4` params — this test is
        about the resolver's value reaching the argv, not the threshold.
        """
        captured: dict = {}

        def fake_stream(cmd: list[str], total_tests: int | None = None) -> dict:
            captured["cmd"] = cmd
            captured["total_tests"] = total_tests
            return {"name": "pytest", "passed": True, "detail": ""}

        with (
            patch.object(quality_gate, "_pytest_workers", return_value=workers_value),
            patch.object(
                quality_gate,
                "_collect_test_count",
                return_value=quality_gate._SERIAL_MAX_TESTS + 1,
            ),
            patch.object(quality_gate, "_stream_pytest", side_effect=fake_stream),
        ):
            quality_gate.check_pytest_files(["tests/test_x.py"])

        cmd = captured["cmd"]
        assert ("-n" in cmd) is expected_in_cmd, (
            f"-n presence ({'-n' in cmd}) != expected ({expected_in_cmd}); cmd={cmd!r}"
        )
        if expected_in_cmd:
            n_idx = cmd.index("-n")
            assert cmd[n_idx + 1] == workers_value, f"-n value mismatch; want {workers_value!r}, got {cmd[n_idx + 1]!r}"

    def test_quick_collect_only_uses_cited_paths_not_tests_dir(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Review-fix #01 finding 2: `--quick` count subprocess must collect only
        the cited paths, not walk the entire `tests/` tree.

        `_stream_pytest`'s upfront `pytest --collect-only` call has historically
        been hardcoded to `TESTS_DIR`, costing 1–3s cold even when the caller
        only wants a single file. Wire `collect_targets` end-to-end from
        `check_pytest_files` so the count subprocess receives the same paths
        as the main run.
        """
        popen_calls: list[dict] = []

        class FakePopen:
            def __init__(self, cmd, **kwargs):  # type: ignore[no-untyped-def]
                popen_calls.append({"cmd": list(cmd), "kwargs": kwargs})
                self.stdout = io.StringIO("0 tests collected\n")
                self.stderr = io.StringIO("")
                self.returncode = 0

            def communicate(self, *a, **kw):  # type: ignore[no-untyped-def]
                return ("0 tests collected\n", "")

            def wait(self):  # type: ignore[no-untyped-def]
                return 0

        with (
            patch.object(quality_gate, "_has_xdist", return_value=False),
            patch.object(quality_gate.subprocess, "Popen", FakePopen),
        ):
            quality_gate.check_pytest_files(["tests/test_factories_pytest_opt_out.py"])

        assert len(popen_calls) == 2, f"expected 2 Popen calls, got {len(popen_calls)}"
        collect_cmd = popen_calls[0]["cmd"]
        assert "--collect-only" in collect_cmd

        # The cited file (resolved against REPO_ROOT) must appear in the count
        # cmd; the full tests/ tree path must NOT.
        cited = str(quality_gate.REPO_ROOT / "tests/test_factories_pytest_opt_out.py")
        assert cited in collect_cmd, f"collect-only cmd must include the cited path {cited!r}; got {collect_cmd!r}"
        assert str(quality_gate.TESTS_DIR) not in collect_cmd, (
            f"collect-only cmd must NOT walk full TESTS_DIR; got {collect_cmd!r}"
        )

    @pytest.mark.parametrize(
        "bad_path",
        ["/etc/passwd", "../outside.py", "/tmp/foo.py"],
        ids=["absolute-system", "parent-escape", "absolute-tmp"],
    )
    def test_quick_rejects_paths_outside_repo(
        self,
        bad_path: str,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Review-fix #01 finding 7: `--quick` rejects paths that escape REPO_ROOT.

        `REPO_ROOT / "/etc/passwd"` silently discards REPO_ROOT (pathlib
        semantics) and `../foo` walks out of the tree. Both must error
        with exit 2 + a clear message.
        """
        with (
            patch("sys.argv", ["quality_gate.py", "--quick", bad_path]),
            pytest.raises(SystemExit) as exc_info,
        ):
            quality_gate.main()
        assert exc_info.value.code == 2
        err = capsys.readouterr().err
        assert "must be inside the repo" in err, f"path-escape message missing/changed: {err!r}"
        assert bad_path in err, f"offending path must appear in error: {err!r}"

    @pytest.mark.parametrize(
        "argv_tail",
        [[""], ["tests/test_foo.py", ""], ["", "tests/test_foo.py"]],
        ids=["only-empty", "trailing-empty", "leading-empty"],
    )
    def test_quick_rejects_empty_string_paths(
        self,
        argv_tail: list[str],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Review-fix #01 finding 8: `--quick ""` must NOT silently subvert
        the contract.

        argparse `nargs="+"` accepts an empty string as a positional, and
        `REPO_ROOT / ""` resolves back to REPO_ROOT, so pytest would walk
        the entire suite. Reject empty-string paths explicitly.
        """
        with (
            patch("sys.argv", ["quality_gate.py", "--quick", *argv_tail]),
            pytest.raises(SystemExit) as exc_info,
        ):
            quality_gate.main()
        assert exc_info.value.code == 2
        err = capsys.readouterr().err
        assert "must be non-empty" in err, f"empty-path message missing/changed: {err!r}"


# --- QS-290 S-1: serial fast path for small test-file runs ---


class _CountingFakePopen:
    """A `subprocess.Popen` stand-in that records every spawned argv.

    `collect_stdout` is what the `--collect-only` probe reads via
    `communicate()`; `run_stdout` is streamed line-by-line as the main
    pytest run's stdout. `returncode` is what the main run exits with.
    """

    calls: list[list[str]] = []
    collect_stdout = "0 tests collected\n"
    collect_returncode = 0
    run_stdout = ""
    run_returncode = 0

    def __init__(self, cmd, **kwargs):  # type: ignore[no-untyped-def]
        type(self).calls.append(list(cmd))
        self._is_collect = "--collect-only" in cmd
        text = type(self).collect_stdout if self._is_collect else type(self).run_stdout
        self.stdout = io.StringIO(text)
        self.stderr = io.StringIO("")
        self.returncode = type(self).collect_returncode if self._is_collect else type(self).run_returncode

    def communicate(self, *a, **kw):  # type: ignore[no-untyped-def]
        return (self.stdout.getvalue(), "")

    def wait(self):  # type: ignore[no-untyped-def]
        return self.returncode


def _fake_popen(
    *,
    collect_stdout: str = "0 tests collected\n",
    collect_returncode: int = 0,
    run_stdout: str = "",
    run_returncode: int = 0,
) -> type[_CountingFakePopen]:
    """Build a fresh `_CountingFakePopen` subclass with its own `calls` list."""
    return type(
        "FakePopen",
        (_CountingFakePopen,),
        {
            "calls": [],
            "collect_stdout": collect_stdout,
            "collect_returncode": collect_returncode,
            "run_stdout": run_stdout,
            "run_returncode": run_returncode,
        },
    )


class TestCollectTestCount:
    """QS-290 (S-1): `_collect_test_count` is the extracted collect-only probe.

    It returns `int` on a parseable count and `None` when the count is
    unknown — `None` is NOT 0: callers must fall back to `-n auto` rather
    than mistake an unparseable probe for a tiny run.
    """

    def test_returns_parsed_count(self) -> None:
        fake = _fake_popen(collect_stdout="123 tests collected in 1.2s\n")
        with patch.object(quality_gate.subprocess, "Popen", fake):
            assert quality_gate._collect_test_count(["/x/tests"]) == 123
        assert len(fake.calls) == 1
        assert "--collect-only" in fake.calls[0]
        assert "/x/tests" in fake.calls[0]

    @pytest.mark.parametrize(
        ("stdout", "expected"),
        [
            ("3 tests collected in 0.00s\n", 3),
            ("1/3 tests collected (2 deselected) in 0.00s\n", 1),
            ("12/340 tests collected (328 deselected) in 1.20s\n", 12),
        ],
        ids=["plain", "deselected", "deselected-large"],
    )
    def test_parses_the_deselection_form(self, stdout: str, expected: int) -> None:
        """pytest prints `N/M tests collected (K deselected)` whenever anything
        deselects — a `-k`/`-m` in `pytest.ini`'s `addopts` (a `slow` marker is
        already declared here) or a `pytest_collection_modifyitems` hook.

        Verified against real pytest:
            plain:       `3 tests collected in 0.01s`
            deselected:  `1/3 tests collected (2 deselected) in 0.00s`

        `.match()` anchors at position 0, so the `1/` prefix made this return
        `None` → `_resolve_files_workers` always answered `-n auto` → the serial
        fast path this story exists to deliver silently stopped existing, with
        no warning and no symptom but the lost seconds. The SELECTED count is
        the numerator — that is what actually runs.
        """
        fake = _fake_popen(collect_stdout=stdout)
        with patch.object(quality_gate.subprocess, "Popen", fake):
            assert quality_gate._collect_test_count(["/x"]) == expected

    def test_a_parametrize_id_cannot_masquerade_as_the_summary(self) -> None:
        """`.search()` is unanchored, so a parametrized test ID printed by
        `--collect-only` can satisfy the pattern BEFORE the real summary line.

        Verified: a param value of `"12/340 tests collected (328 deselected)"`
        yields an id the probe parses, returning 12 for a 3-test file — silently
        corrupting both the worker decision and the progress denominator, with
        no symptom. Latent today only because `TestCollectTestCount` happens to
        pin `ids=[...]`; dropping that would arm it. Real ids always begin with
        the file path, so anchoring at column 0 is immune.
        """
        fake = _fake_popen(
            collect_stdout=(
                "tests/test_x.py::test_p[12/340 tests collected (328 deselected)]\n3 tests collected in 0.01s\n"
            )
        )
        with patch.object(quality_gate.subprocess, "Popen", fake):
            assert quality_gate._collect_test_count(["/x"]) == 3

    def test_returns_one_for_singular_wording(self) -> None:
        fake = _fake_popen(collect_stdout="1 test collected in 0.1s\n")
        with patch.object(quality_gate.subprocess, "Popen", fake):
            assert quality_gate._collect_test_count(["/x"]) == 1

    def test_returns_none_when_unparseable(self) -> None:
        fake = _fake_popen(collect_stdout="ERROR: file or directory not found\n")
        with patch.object(quality_gate.subprocess, "Popen", fake):
            assert quality_gate._collect_test_count(["/x"]) is None

    def test_nonzero_returncode_is_unknown(self) -> None:
        """A partially-failed collection prints a
        parseable count (`"5 tests collected, 2 errors"`) alongside a non-zero
        exit. Trusting that number silently routed a broken collection onto the
        serial fast path. A non-zero rc is exactly the "unknown" the docstring
        already argues must degrade to `-n auto`."""
        fake = _fake_popen(
            collect_stdout="5 tests collected, 2 errors in 0.4s\n",
            collect_returncode=2,
        )
        with patch.object(quality_gate.subprocess, "Popen", fake):
            assert quality_gate._collect_test_count(["/x"]) is None

    def test_zero_returncode_with_a_count_is_trusted(self) -> None:
        """The negative half: a clean collection is still used."""
        fake = _fake_popen(collect_stdout="5 tests collected in 0.4s\n")
        with patch.object(quality_gate.subprocess, "Popen", fake):
            assert quality_gate._collect_test_count(["/x"]) == 5

    def test_exit_5_is_a_known_zero_not_unknown(self) -> None:
        """pytest exits **5** for "no tests collected" — a KNOWN count of zero.

        Verified: `pytest --collect-only -q test_empty.py` prints
        `no tests collected` and exits 5. Folding that into "unknown" made
        `_resolve_files_workers` return `-n auto` and spin up xdist for a target
        with zero tests — precisely the fixed overhead S-1 exists to remove — and
        left the "a genuine 0 is authoritative" branch unreachable from this
        caller. A partial collection (`5 tests collected, 2 errors`) exits **2**,
        so the protection against trusting that count is untouched.
        """
        fake = _fake_popen(collect_stdout="no tests collected in 0.01s\n", collect_returncode=5)
        with patch.object(quality_gate.subprocess, "Popen", fake):
            assert quality_gate._collect_test_count(["/x"]) == 0

    @pytest.mark.parametrize("rc", [1, 2, 3, 4], ids=["failures", "interrupted", "internal", "usage"])
    def test_other_nonzero_codes_stay_unknown(self, rc: int) -> None:
        fake = _fake_popen(collect_stdout="5 tests collected, 2 errors\n", collect_returncode=rc)
        with patch.object(quality_gate.subprocess, "Popen", fake):
            assert quality_gate._collect_test_count(["/x"]) is None

    def test_probe_is_bounded_by_a_timeout(self) -> None:
        """Every other inner-loop subprocess in this module is bounded (`_run`'s
        `timeout`, used for `git fetch` and diff-cover). An unbounded collection
        probe could block the sub-15 s promise indefinitely."""
        seen: dict = {}
        killed: list[bool] = []

        class HangingPopen(_CountingFakePopen):
            calls: list[list[str]] = []
            _n = 0

            def communicate(self, *a, **kw):  # type: ignore[no-untyped-def]
                type(self)._n += 1
                if type(self)._n == 1:
                    seen.update(kw)
                    raise subprocess.TimeoutExpired(cmd=["pytest"], timeout=kw.get("timeout"))
                # A real `communicate()` after `kill()` returns normally — it is
                # how the child gets reaped.
                return ("", "")

            def kill(self):  # type: ignore[no-untyped-def]
                killed.append(True)

        with patch.object(quality_gate.subprocess, "Popen", HangingPopen):
            assert quality_gate._collect_test_count(["/x"]) is None
        assert seen.get("timeout") == quality_gate._COLLECT_TIMEOUT_SECONDS
        assert killed, "the hung probe must be killed so it cannot outlive the gate"

    def test_reaping_communicate_is_bounded(self) -> None:
        """The reap must not become an unbounded hang.

        If collection leaves a grandchild holding the inherited stdout/stderr
        pipes (a conftest or plugin that spawns a helper at import), `SIGKILL`
        reaches only the direct child, so an unbounded reap turns the 60 s
        collect budget into an indefinite stall of the whole gate — strictly
        worse than the `ResourceWarning` the reap exists to remove.
        """
        seen: list[dict] = []

        class WedgedPopen(_CountingFakePopen):
            calls: list[list[str]] = []

            def communicate(self, *a, **kw):  # type: ignore[no-untyped-def]
                seen.append(kw)
                raise subprocess.TimeoutExpired(cmd=["pytest"], timeout=kw.get("timeout"))

            def kill(self):  # type: ignore[no-untyped-def]
                pass

        with patch.object(quality_gate.subprocess, "Popen", WedgedPopen):
            # A second TimeoutExpired from the reap must be swallowed, not raised.
            assert quality_gate._collect_test_count(["/x"]) is None
        assert len(seen) == 2, seen
        assert seen[1].get("timeout") == quality_gate._COLLECT_REAP_TIMEOUT_SECONDS

    def test_killed_probe_is_reaped(self) -> None:
        """`kill()` alone leaves the child unreaped with both pipes open, so
        CPython prints `ResourceWarning: subprocess N is still running` into the
        middle of gate output. The kill must be followed by a `communicate()`.
        """
        events: list[str] = []

        class HangingPopen(_CountingFakePopen):
            calls: list[list[str]] = []

            def communicate(self, *a, **kw):  # type: ignore[no-untyped-def]
                events.append("communicate")
                if len(events) == 1:  # the first (timed-out) wait
                    raise subprocess.TimeoutExpired(cmd=["pytest"], timeout=1)
                return ("", "")

            def kill(self):  # type: ignore[no-untyped-def]
                events.append("kill")

        with patch.object(quality_gate.subprocess, "Popen", HangingPopen):
            assert quality_gate._collect_test_count(["/x"]) is None
        assert events == ["communicate", "kill", "communicate"], events

    def test_pins_utf8_replace_and_no_coverage_core(self) -> None:
        """Same encoding contract as the run it precedes (S5), and the probe
        must NOT inherit `COVERAGE_CORE` (coverage is inactive at collection)."""
        seen: dict = {}

        class FakePopen(_CountingFakePopen):
            calls: list[list[str]] = []

            def __init__(self, cmd, **kwargs):  # type: ignore[no-untyped-def]
                seen.update(kwargs)
                super().__init__(cmd, **kwargs)

        with patch.object(quality_gate.subprocess, "Popen", FakePopen):
            quality_gate._collect_test_count(["/x"])
        assert seen.get("encoding") == "utf-8"
        assert seen.get("errors") == "replace"
        assert "env" not in seen, f"the probe must inherit the parent env verbatim: {seen!r}"


class TestStreamPytestTotalTests:
    """QS-290 (S-1/S-5): `_stream_pytest` takes ONE `total_tests` parameter.

    `None` → collect the whole `TESTS_DIR` denominator itself (the full-gate
    and seed paths). An int → trust the caller and spawn NOTHING extra.
    """

    def test_int_total_spawns_no_collect_subprocess(self) -> None:
        fake = _fake_popen(run_stdout="..\n2 passed in 0.1s\n")
        with patch.object(quality_gate.subprocess, "Popen", fake):
            quality_gate._stream_pytest(["pytest"], total_tests=7)
        assert len(fake.calls) == 1, f"expected only the run, got {fake.calls!r}"
        assert not any("--collect-only" in c for c in fake.calls)

    def test_none_total_collects_tests_dir(self) -> None:
        fake = _fake_popen(collect_stdout="9 tests collected\n", run_stdout="")
        with patch.object(quality_gate.subprocess, "Popen", fake):
            quality_gate._stream_pytest(["pytest"], total_tests=None)
        assert len(fake.calls) == 2
        assert str(quality_gate.TESTS_DIR) in fake.calls[0]

    # --- 0 must not double as "unknown" ---

    def test_learn_sentinel_is_distinct_from_a_genuine_zero(self) -> None:
        """`0` meant both "genuinely no tests" and "unknown, learn from the
        stream", which contradicted the `None`-vs-`0` care taken in
        `_collect_test_count`. A named negative sentinel is impossible as a real
        count, so it cannot collide, and keeps ONE parameter (four reviewers
        rejected re-splitting it)."""
        assert quality_gate._LEARN_FROM_STREAM < 0

    def test_genuine_zero_does_not_learn_from_the_stream(self, capsys: pytest.CaptureFixture[str]) -> None:
        """A caller that KNOWS the target collects 0 tests is authoritative; a
        stray `[N/M]` must not silently redefine its denominator."""
        fake = _fake_popen(run_stdout="..            [ 2/99]\n2 passed in 0.1s\n")
        with patch.object(quality_gate.subprocess, "Popen", fake):
            quality_gate._stream_pytest(["pytest"], total_tests=0)
        err = capsys.readouterr().err
        assert "/99" not in err, err

    def test_learn_sentinel_does_learn_from_the_stream(self, capsys: pytest.CaptureFixture[str]) -> None:
        fake = _fake_popen(run_stdout="..            [ 2/20]\n2 passed in 0.1s\n")
        with patch.object(quality_gate.subprocess, "Popen", fake):
            quality_gate._stream_pytest(["pytest"], total_tests=quality_gate._LEARN_FROM_STREAM)
        assert "(2/20)" in capsys.readouterr().err

    # --- Keep a terminal line on a 0-test run ---

    def test_zero_selected_run_still_reports_done(self, capsys: pytest.CaptureFixture[str]) -> None:
        """The single most common inner-loop invocation is a `.py` change that
        testmon deselects to 0 tests. The `total_tests > 0 or final_total > 0`
        guard made the `pytest: done (…)` line vanish there, leaving NOTHING
        between `selecting impacted tests (testmon)…` and the verdict. The old
        `done (0/6912)` had the wrong denominator but did confirm the pass ran.
        """
        fake = _fake_popen(run_stdout="no tests ran in 0.4s\n")
        with patch.object(quality_gate.subprocess, "Popen", fake):
            quality_gate._stream_pytest(["pytest"], total_tests=quality_gate._LEARN_FROM_STREAM)
        err = capsys.readouterr().err
        assert "pytest: done (0/0)" in err, err
        assert "passed=0 failed=0 errors=0" in err, err


class TestSerialFastPath:
    """QS-290 (S-1, AC7/AC8): `check_pytest_files` skips the xdist spin-up for
    small targets, using ONE collect-only probe for both the denominator and
    the worker decision."""

    @staticmethod
    def _run(count: int | None) -> dict:
        captured: dict = {}

        def fake_stream(cmd: list[str], total_tests: int | None = None) -> dict:
            captured["cmd"] = cmd
            captured["total_tests"] = total_tests
            return {"name": "pytest", "passed": True, "detail": ""}

        with (
            patch.object(quality_gate, "_has_xdist", return_value=True),
            patch.object(quality_gate, "_collect_test_count", return_value=count),
            patch.object(quality_gate, "_stream_pytest", side_effect=fake_stream),
        ):
            quality_gate.check_pytest_files(["tests/test_x.py"])
        return captured

    def test_at_threshold_runs_serial(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cap = self._run(quality_gate._SERIAL_MAX_TESTS)
        assert "-n" not in cap["cmd"], cap["cmd"]
        assert cap["total_tests"] == quality_gate._SERIAL_MAX_TESTS
        err = capsys.readouterr().err
        assert err.startswith("[pytest] "), err
        assert f"{quality_gate._SERIAL_MAX_TESTS} tests <= {quality_gate._SERIAL_MAX_TESTS}" in err, err
        assert "single-process" in err, err

    def test_just_above_threshold_uses_xdist(self, monkeypatch: pytest.MonkeyPatch) -> None:
        cap = self._run(quality_gate._SERIAL_MAX_TESTS + 1)
        assert cap["cmd"][cap["cmd"].index("-n") + 1] == "auto"
        assert cap["total_tests"] == quality_gate._SERIAL_MAX_TESTS + 1

    def test_unknown_count_uses_xdist_and_learn_sentinel(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """AC7: `None` is unknown → `-n auto`, and NOT forwarded as `None` (which
        `_stream_pytest` would read as "collect the whole tree yourself" and
        spawn a second probe).

        The forwarded value is now the explicit
        `_LEARN_FROM_STREAM` sentinel rather than `0`, so a genuine zero-test
        target stays distinguishable from an unknown one.
        """
        cap = self._run(None)
        assert cap["cmd"][cap["cmd"].index("-n") + 1] == "auto"
        assert cap["total_tests"] == quality_gate._LEARN_FROM_STREAM

    def test_no_xdist_stays_serial_without_banner(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:

        def fake_stream(cmd: list[str], total_tests: int | None = None) -> dict:
            return {"name": "pytest", "passed": True, "detail": ""}

        with (
            patch.object(quality_gate, "_has_xdist", return_value=False),
            patch.object(quality_gate, "_collect_test_count", return_value=3),
            patch.object(quality_gate, "_stream_pytest", side_effect=fake_stream),
        ):
            quality_gate.check_pytest_files(["tests/test_x.py"])
        assert "single-process" not in capsys.readouterr().err

    def test_argv_requests_the_count_progress_style(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """On an unknown count `check_pytest_files` forwards `_LEARN_FROM_STREAM`,
        but with a plain `-q` argv pytest prints `[NN%]` — the `[N/M]` shape never
        appears and the denominator is never learned, so mid-run progress silently
        vanished on exactly that path (the retired whole-tree `--collect-only`
        used to supply a denominator here)."""
        cap = self._run(None)
        cmd = cap["cmd"]
        assert "-o" in cmd, cmd
        assert cmd[cmd.index("-o") + 1] == "console_output_style=count", cmd

    def test_progress_is_emitted_on_the_unknown_count_path(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """End-to-end: unknown count → the run's own `[N/M]` yields progress."""
        fake = _fake_popen(
            collect_stdout="ERROR: unparseable\n",
            collect_returncode=3,
            run_stdout="..  [ 2/20]\n..  [ 4/20]\n4 passed in 0.2s\n",
        )
        with (
            patch.object(quality_gate, "_has_xdist", return_value=True),
            patch.object(quality_gate.subprocess, "Popen", fake),
        ):
            quality_gate.check_pytest_files(["tests/test_x.py"])
        assert "(2/20)" in capsys.readouterr().err

    def test_zero_test_target_runs_serial(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """`--quick` on a path with no tests (pytest rc 5 → a KNOWN 0) takes the
        serial fast path instead of booting xdist for nothing."""
        cap = self._run(0)
        assert "-n" not in cap["cmd"], cap["cmd"]
        assert cap["total_tests"] == 0

    def test_exactly_one_collect_only_subprocess(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """AC7: one `--collect-only` spawn per `check_pytest_files` call — the
        count feeds BOTH the worker decision and the progress denominator."""
        fake = _fake_popen(collect_stdout="3 tests collected\n")
        with (
            patch.object(quality_gate, "_has_xdist", return_value=True),
            patch.object(quality_gate.subprocess, "Popen", fake),
        ):
            quality_gate.check_pytest_files(["tests/test_x.py"])
        collect_spawns = [c for c in fake.calls if "--collect-only" in c]
        assert len(collect_spawns) == 1, f"expected 1 collect-only spawn, got {fake.calls!r}"
        assert len(fake.calls) == 2, fake.calls


class TestPytestExitCodeFidelity:
    """QS-290 AC13 (permanent): a non-zero pytest exit propagates through
    `_stream_pytest` / `check_pytest_files` on BOTH argv shapes, and the
    reported count matches what pytest reported.

    This story rewrites the very code path used to verify itself, so a
    vacuous green is the specific risk worth a permanent guard.
    """

    _STDOUT = "..F\n2 passed, 1 failed in 0.3s\n"

    @pytest.mark.parametrize(
        ("count", "expect_xdist"),
        [(3, False), (500, True)],
        ids=["serial", "xdist"],
    )
    def test_failure_propagates_and_count_is_reported(
        self,
        count: int,
        expect_xdist: bool,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        fake = _fake_popen(
            collect_stdout=f"{count} tests collected\n",
            run_stdout=self._STDOUT,
            run_returncode=1,
        )
        with (
            patch.object(quality_gate, "_has_xdist", return_value=True),
            patch.object(quality_gate.subprocess, "Popen", fake),
        ):
            result = quality_gate.check_pytest_files(["tests/test_x.py"])

        assert result["passed"] is False
        assert result["returncode"] == 1
        run_cmd = fake.calls[1]
        assert ("-n" in run_cmd) is expect_xdist, run_cmd
        err = capsys.readouterr().err
        # pytest reported 2 passed + 1 failed → the terminal line reports 3.
        assert "done (3/" in err, err
        assert "passed=2 failed=1" in err, err

    @pytest.mark.parametrize("rc", [1, 2, 5], ids=["failures", "collect-error", "internal"])
    def test_stream_pytest_surfaces_raw_returncode(self, rc: int) -> None:
        fake = _fake_popen(run_stdout=self._STDOUT, run_returncode=rc)
        with patch.object(quality_gate.subprocess, "Popen", fake):
            result = quality_gate._stream_pytest(["pytest"], total_tests=3)
        assert result["returncode"] == rc
        assert result["passed"] is False


# --- QS-290 S-5: denominator from the run's own output, no collect-only ---


class TestCountProgressSuffix:
    """QS-290 (S-5, AC6): `-o console_output_style=count` makes pytest print
    `[N/M]` instead of `[NN%]`, under `-q` in BOTH serial and xdist mode, and
    it reports the SELECTED count under deselection. `_clean_pytest_line` must
    strip that shape too, or a progress line stops being "all progress
    characters" and the dot tally silently breaks.
    """

    @pytest.mark.parametrize(
        "raw",
        [
            "... [3/3]",
            "...                     [  3/682]",
            "[gw0] ...                [ 69/682]",
            "... [43%]",
        ],
        ids=["count-tight", "count-padded", "xdist-count", "legacy-percent"],
    )
    def test_progress_suffixes_are_stripped(self, raw: str) -> None:
        assert quality_gate._clean_pytest_line(raw) == "..."

    def test_stripped_line_still_tallies(self) -> None:
        text = "..F                    [  3/100]\n"
        counts = quality_gate._parse_pytest_output(text)
        assert counts["passed"] == 2
        assert counts["failed"] == 1

    def test_count_suffix_re_captures_only_the_total(self) -> None:
        """The `current` group was captured but
        never used, so a future edit could silently shift `group(2)`."""
        m = quality_gate._COUNT_SUFFIX_RE.search("...   [ 69/682]")
        assert m is not None
        assert m.groups() == ("682",), m.groups()

    def test_build_testmon_cmd_requests_count_style(self) -> None:
        """AC6: the impacted pass asks pytest for the count style so the
        denominator can be read off the run itself."""
        with patch.object(quality_gate, "_pytest_workers", return_value=None):
            cmd = quality_gate._build_testmon_cmd()
        assert "-o" in cmd
        assert cmd[cmd.index("-o") + 1] == "console_output_style=count"


class TestStreamPytestLearnsDenominator:
    """QS-290 (S-5, AC6): with `total_tests=0`, `_stream_pytest` learns the
    denominator from the first `[N/M]` suffix in the stream instead of paying
    for an upfront `--collect-only` subprocess.
    """

    def test_learns_total_from_stream_and_emits_existing_format(self, capsys: pytest.CaptureFixture[str]) -> None:
        stream = "..                 [ 2/20]\n..                 [ 4/20]\n4 passed in 0.2s\n"
        fake = _fake_popen(run_stdout=stream)
        with patch.object(quality_gate.subprocess, "Popen", fake):
            quality_gate._stream_pytest(["pytest"], total_tests=quality_gate._LEARN_FROM_STREAM)
        assert len(fake.calls) == 1, f"no collect-only may be spawned: {fake.calls!r}"
        err = capsys.readouterr().err
        assert "  pytest: 10% (2/20) | passed=2 failed=0 errors=0" in err, err
        assert "  pytest: done (4/20) | passed=4 failed=0 errors=0" in err, err

    def test_no_count_suffix_emits_no_percentage_and_falls_back(self, capsys: pytest.CaptureFixture[str]) -> None:
        """AC6: with no `[N/M]` ever seen, no percentage line is emitted and the
        terminal line's denominator falls back to the observed count."""
        fake = _fake_popen(run_stdout="...\n3 passed in 0.1s\n")
        with patch.object(quality_gate.subprocess, "Popen", fake):
            quality_gate._stream_pytest(["pytest"], total_tests=quality_gate._LEARN_FROM_STREAM)
        err = capsys.readouterr().err
        assert "%" not in err, err
        assert "  pytest: done (3/3) | passed=3 failed=0 errors=0" in err, err

    def test_non_progress_line_cannot_seed_the_denominator(self, capsys: pytest.CaptureFixture[str]) -> None:
        """The learn block latched the FIRST line anywhere in the stream matching
        `[N/M]`, not the first *progress* line. Collection errors print before any
        progress, so a traceback or source line ending in that shape — e.g.
        `RATIO = SCALE[1/2]` — set a bogus denominator for the whole run and the
        progress line then read `100% (2/2)` for a 40-test run. Cosmetic (the
        verdict comes from the exit code), but actively misleading.
        """
        stream = "ERROR collecting tests/test_x.py\n    RATIO = SCALE[1/2]\n....  [ 4/40]\n4 passed in 0.2s\n"
        fake = _fake_popen(run_stdout=stream)
        with patch.object(quality_gate.subprocess, "Popen", fake):
            quality_gate._stream_pytest(["pytest"], total_tests=quality_gate._LEARN_FROM_STREAM)
        err = capsys.readouterr().err
        assert "/2)" not in err, f"a non-progress line seeded the denominator: {err!r}"
        assert "(4/40)" in err, err

    def test_caller_count_wins_over_the_stream(self, capsys: pytest.CaptureFixture[str]) -> None:
        """A caller-supplied count is authoritative — the stream must not
        overwrite it (the `--quick` path already paid for a real collection)."""
        fake = _fake_popen(run_stdout="..                 [ 2/20]\n2 passed in 0.1s\n")
        with patch.object(quality_gate.subprocess, "Popen", fake):
            quality_gate._stream_pytest(["pytest"], total_tests=2)
        assert "  pytest: done (2/2) |" in capsys.readouterr().err


class TestImpactedPassNoCollectOnly:
    """The impacted pass spawns no collect-only probe."""

    def test_run_impacted_pass_learns_its_denominator(self, tmp_path: Path) -> None:
        xml = tmp_path / "coverage.xml"
        captured: dict = {}

        def fake_stream(cmd: list[str], total_tests: int | None = None) -> dict:
            captured["total_tests"] = total_tests
            xml.write_text("<coverage/>")
            return {"name": "pytest", "passed": True}

        with (
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "TESTMON_DATA", tmp_path / ".testmondata"),
            patch.object(quality_gate, "_reset_coverage_data"),
            patch.object(quality_gate, "COVERAGE_XML", xml),
            patch.object(quality_gate, "_build_testmon_cmd", return_value=["pytest"]),
            patch.object(quality_gate, "_stream_pytest", side_effect=fake_stream),
            patch.object(quality_gate, "_run", return_value=_cp(0, stdout="100%")),
        ):
            quality_gate._run_impacted_pass("origin/main")
        assert captured["total_tests"] == quality_gate._LEARN_FROM_STREAM, (
            "the impacted pass must not ask _stream_pytest to collect a denominator"
        )


# ===========================================================================
# QS-276 — `--impacted` inner loop + `--seed-testmon`
# ===========================================================================


def _cp(returncode: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    """Build a CompletedProcess stand-in for mocking `quality_gate._run`."""
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


class TestImpactedToolingAvailable:
    """`_impacted_tooling_available` probes the venv for testmon + diff_cover."""

    @pytest.mark.parametrize(
        ("probe_rc", "expected"),
        [(0, True), (1, False)],
        ids=["both-importable", "missing"],
    )
    def test_probe_result_maps_to_bool(self, probe_rc: int, expected: bool) -> None:
        with patch.object(quality_gate, "_run", return_value=_cp(probe_rc)) as mock_run:
            assert quality_gate._impacted_tooling_available() is expected
        # Probes the venv interpreter, not the orchestrator.
        cmd = mock_run.call_args.args[0]
        assert cmd[0] == quality_gate.VENV_PYTHON
        assert "diff_cover" in cmd[-1] and "testmon" in cmd[-1]


class TestIsCi:
    """`_is_ci` recognizes the `CI` env var and the GitHub Actions provider var."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("true", True),
            ("1", True),
            ("TRUE", True),
            ("  true ", True),
            # review-fix N3: broaden the truthy set beyond {1, true}.
            ("yes", True),
            ("on", True),
            # review-fix NH4: single-letter spellings some providers emit.
            ("y", True),
            ("t", True),
            ("T", True),
            ("false", False),
            ("0", False),
            ("n", False),
            ("", False),
        ],
    )
    def test_ci_env(self, value: str, expected: bool, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
        monkeypatch.setenv("CI", value)
        assert quality_gate._is_ci() is expected

    def test_ci_unset_is_false(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("CI", raising=False)
        monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
        assert quality_gate._is_ci() is False

    def test_github_actions_provider_var_honored(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """review-fix N3: GitHub Actions sets GITHUB_ACTIONS=true even if CI is unset."""
        monkeypatch.delenv("CI", raising=False)
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        assert quality_gate._is_ci() is True


class TestResolveDiffBase:
    """`_resolve_diff_base` walks origin/main → main → upstream merge-base."""

    @staticmethod
    def _router(
        rev_parse: dict[str, int],
        *,
        upstream: tuple[int, str] = (1, ""),
        merge_base: tuple[int, str] = (1, ""),
        reachable: dict[str, int] | None = None,
        git_path: tuple[int, str] = (1, ""),
        remote_url: tuple[int, str] = (0, "github"),
    ):
        """Build a `_run` side_effect keyed on the git subcommand.

        `reachable` (NH2) maps a candidate ref → returncode for the
        `git merge-base <ref> HEAD` reachability probe; default 0
        (reachable) so the pre-NH2 tests keep passing unchanged.

        `remote_url` answers `git remote get-url origin`; the default matches the
        `_marker` helper's FETCH_HEAD content so the TTL can arm.

        `git_path` (QS-290 S-7) answers `git rev-parse --git-path FETCH_HEAD`.
        The default `(1, "")` means "no marker resolvable" → fetch exactly as
        before the TTL existed. Without this EXPLICIT arm an unmatched
        `--git-path` fell into the `@{u}` arm and passed only by luck.
        """
        reachable = reachable or {}

        def _side_effect(cmd: list[str], *_a, **_k) -> subprocess.CompletedProcess[str]:
            if cmd[:2] == ["git", "fetch"]:
                return _cp(0)
            if cmd[:3] == ["git", "rev-parse", "--git-path"]:
                return _cp(git_path[0], stdout=git_path[1])
            if cmd[:2] == ["git", "remote"]:
                return _cp(remote_url[0], stdout=remote_url[1])
            if cmd[:3] == ["git", "rev-parse", "--verify"]:
                return _cp(rev_parse.get(cmd[3], 1))
            if cmd[:2] == ["git", "rev-parse"]:  # @{u} upstream lookup
                return _cp(upstream[0], stdout=upstream[1])
            if cmd[:2] == ["git", "merge-base"]:
                # NH2 reachability probe is `merge-base <ref> HEAD`; the
                # upstream-path call is `merge-base HEAD <tracked>`.
                if cmd[3] == "HEAD":
                    return _cp(reachable.get(cmd[2], 0))
                return _cp(merge_base[0], stdout=merge_base[1])
            raise AssertionError(f"unexpected cmd {cmd!r}")

        return _side_effect

    def test_origin_main_wins(self, capsys: pytest.CaptureFixture[str]) -> None:
        with patch.object(quality_gate, "_run", side_effect=self._router({"origin/main": 0, "main": 0})):
            assert quality_gate._resolve_diff_base() == "origin/main"
        # review-fix NH2 (#05): the chosen base is announced for debuggability.
        assert "diff base: origin/main" in capsys.readouterr().err

    @staticmethod
    def _fetch_calls(mock_run) -> list:  # type: ignore[no-untyped-def]
        """Select the `git fetch` invocations by PREDICATE, not by index.

        QS-290 (S-7) put the `rev-parse --git-path FETCH_HEAD` TTL probe ahead
        of the fetch, so index 0 is no longer the fetch.
        """
        return [c for c in mock_run.call_args_list if c.args[0][:2] == ["git", "fetch"]]

    def test_fetches_origin_main_before_resolving_refs(self) -> None:
        with patch.object(quality_gate, "_run", side_effect=self._router({"origin/main": 0})) as mock_run:
            quality_gate._resolve_diff_base()
        argvs = [c.args[0] for c in mock_run.call_args_list]
        fetch_idx = argvs.index(["git", "fetch", "origin", "main"])
        verify_idx = next(i for i, a in enumerate(argvs) if a[:3] == ["git", "rev-parse", "--verify"])
        assert fetch_idx < verify_idx, argvs

    def test_falls_back_to_local_main(self) -> None:
        with patch.object(quality_gate, "_run", side_effect=self._router({"origin/main": 1, "main": 0})):
            assert quality_gate._resolve_diff_base() == "main"

    def test_falls_back_to_upstream_merge_base(self, capsys: pytest.CaptureFixture[str]) -> None:
        router = self._router(
            {"origin/main": 1, "main": 1},
            upstream=(0, "origin/feature"),
            merge_base=(0, "deadbeefcafe"),
        )
        with patch.object(quality_gate, "_run", side_effect=router):
            assert quality_gate._resolve_diff_base() == "deadbeefcafe"
        assert "diff base: deadbeefcafe" in capsys.readouterr().err

    def test_none_when_no_upstream(self) -> None:
        router = self._router({"origin/main": 1, "main": 1}, upstream=(1, ""))
        with patch.object(quality_gate, "_run", side_effect=router):
            assert quality_gate._resolve_diff_base() is None

    def test_none_when_merge_base_fails(self) -> None:
        router = self._router(
            {"origin/main": 1, "main": 1},
            upstream=(0, "origin/feature"),
            merge_base=(1, ""),
        )
        with patch.object(quality_gate, "_run", side_effect=router):
            assert quality_gate._resolve_diff_base() is None

    def test_fetch_is_bounded_by_timeout(self) -> None:
        """review-fix S1: the hot-path fetch must pass a subprocess timeout."""
        with patch.object(quality_gate, "_run", side_effect=self._router({"origin/main": 0})) as mock_run:
            quality_gate._resolve_diff_base()
        fetch_calls = self._fetch_calls(mock_run)
        assert len(fetch_calls) == 1, [c.args[0] for c in mock_run.call_args_list]
        assert fetch_calls[0].kwargs.get("timeout") == quality_gate._FETCH_TIMEOUT_SECONDS

    def test_fetch_failure_emits_warning(self, capsys: pytest.CaptureFixture[str]) -> None:
        """review-fix S1: a non-zero/timed-out fetch warns so a stale base is observable."""

        def _side_effect(cmd: list[str], *_a, **_k) -> subprocess.CompletedProcess[str]:
            if cmd[:2] == ["git", "fetch"]:
                return _cp(124, stderr="timed out after 15.0s")  # simulate a hung remote
            if cmd[:3] == ["git", "rev-parse", "--verify"] and cmd[3] == "origin/main":
                return _cp(0)
            if cmd[:2] == ["git", "merge-base"]:  # NH2 reachability probe — reachable
                return _cp(0)
            return _cp(1)

        with patch.object(quality_gate, "_run", side_effect=_side_effect):
            base = quality_gate._resolve_diff_base()
        assert base == "origin/main"  # stale local origin/main still resolves
        assert "git fetch origin main` failed/timed out" in capsys.readouterr().err

    def test_skips_origin_main_without_merge_base(self, capsys: pytest.CaptureFixture[str]) -> None:
        """review-fix NH2: a resolvable but unreachable ref (shallow clone) is skipped."""
        router = self._router(
            {"origin/main": 0, "main": 0},
            reachable={"origin/main": 1},  # origin/main has no common ancestor
        )
        with patch.object(quality_gate, "_run", side_effect=router):
            assert quality_gate._resolve_diff_base() == "main"  # falls through to reachable main
        assert "no merge-base with HEAD" in capsys.readouterr().err

    def test_none_when_no_ref_is_reachable(self) -> None:
        """review-fix NH2: both refs resolve but neither is reachable, and no upstream → None."""
        router = self._router(
            {"origin/main": 0, "main": 0},
            reachable={"origin/main": 1, "main": 1},
            upstream=(1, ""),
        )
        with patch.object(quality_gate, "_run", side_effect=router):
            assert quality_gate._resolve_diff_base() is None


class TestFetchTtl:
    """QS-290 (S-7, AC9): `--impacted` TTL-caches its `git fetch origin main`.

    Repeat `.py` runs inside a 10-minute window skip the ~0.5 s (15 s-capped)
    fetch. Staleness direction is safe by construction: an older base yields a
    SUPERSET of changed lines, so a TTL hit can turn a PASS into a FAIL, never
    a FAIL into a PASS.
    """

    def _router(self, marker: Path | None, **kw):  # type: ignore[no-untyped-def]
        return TestResolveDiffBase._router(
            kw.pop("rev_parse", {"origin/main": 0}),
            git_path=(0, str(marker)) if marker is not None else (1, ""),
            **kw,
        )

    # --- the TTL must be armed only by a fetch of ORIGIN's main ---

    def test_marker_recording_another_remotes_main_still_fetches(self, tmp_path: Path) -> None:
        """`branch 'main' of <url>` carries the URL, and matching only the prefix
        accepted ANY remote's main. Verified in a two-remote clone: after
        `git fetch upstream main` the marker reads `branch 'main' of …/upstream`
        while `origin/main` — the ref the base ladder actually resolves — was
        never fetched and may be arbitrarily stale. That is the standard fork
        workflow (`origin` = fork, `upstream` = canonical), and the skip line
        claims `origin/main`, so the marker must support that claim.
        """
        marker = self._marker(tmp_path, age_seconds=1, content="beef\t\tbranch 'main' of https://host/upstream\n")
        router = self._router(marker, remote_url=(0, "https://host/fork"))
        with patch.object(quality_gate, "_run", side_effect=router) as mock_run:
            assert quality_gate._resolve_diff_base() == "origin/main"
        assert len(TestResolveDiffBase._fetch_calls(mock_run)) == 1

    def test_marker_recording_origins_main_skips(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        marker = self._marker(tmp_path, age_seconds=30, content="beef\t\tbranch 'main' of https://host/fork\n")
        router = self._router(marker, remote_url=(0, "https://host/fork"))
        with patch.object(quality_gate, "_run", side_effect=router) as mock_run:
            assert quality_gate._resolve_diff_base() == "origin/main"
        assert TestResolveDiffBase._fetch_calls(mock_run) == []
        assert "fetch skipped" in capsys.readouterr().err

    def test_dot_git_suffix_does_not_break_the_match(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        """git STRIPS a trailing `.git` when writing FETCH_HEAD but
        `git remote get-url origin` keeps it — verified on this very repo
        (`…/quiet-solar.git` vs `…/quiet-solar`) and in a local clone with an
        explicit `.git` path. A naive equality check would therefore never match
        and would silently disable the TTL everywhere — the same
        feature-deleting trap that ruled out keying on `refs/remotes/origin/main`.
        """
        marker = self._marker(tmp_path, age_seconds=30, content="beef\t\tbranch 'main' of https://host/repo\n")
        router = self._router(marker, remote_url=(0, "https://host/repo.git"))
        with patch.object(quality_gate, "_run", side_effect=router) as mock_run:
            quality_gate._resolve_diff_base()
        assert TestResolveDiffBase._fetch_calls(mock_run) == []
        assert "fetch skipped" in capsys.readouterr().err

    def test_unresolvable_origin_url_still_fetches(self, tmp_path: Path) -> None:
        """No `origin` remote at all (or any probe failure) → unknown → fetch."""
        marker = self._marker(tmp_path, age_seconds=30)
        router = self._router(marker, remote_url=(128, ""))
        with patch.object(quality_gate, "_run", side_effect=router) as mock_run:
            assert quality_gate._resolve_diff_base() == "origin/main"
        assert len(TestResolveDiffBase._fetch_calls(mock_run)) == 1

    def test_empty_origin_url_still_fetches(self, tmp_path: Path) -> None:
        marker = self._marker(tmp_path, age_seconds=30)
        router = self._router(marker, remote_url=(0, "  \n"))
        with patch.object(quality_gate, "_run", side_effect=router) as mock_run:
            assert quality_gate._resolve_diff_base() == "origin/main"
        assert len(TestResolveDiffBase._fetch_calls(mock_run)) == 1

    @staticmethod
    def _marker(
        tmp_path: Path,
        age_seconds: float,
        content: str = "deadbeef\t\tbranch 'main' of github\n",
    ) -> Path:
        marker = tmp_path / "FETCH_HEAD"
        marker.write_text(content)
        stamp = time.time() - age_seconds
        os.utime(marker, (stamp, stamp))
        return marker

    def test_marker_path_comes_from_git_rev_parse_git_path(self, tmp_path: Path) -> None:
        """AC9: the marker is resolved via git, never hardcoded — in a LINKED
        worktree `.git` is a FILE, so a literal `.git/FETCH_HEAD` would be a
        path under a non-directory and the TTL would silently never hit."""
        marker = self._marker(tmp_path, age_seconds=60)
        with patch.object(quality_gate, "_run", side_effect=self._router(marker)) as mock_run:
            quality_gate._resolve_diff_base()
        probes = [c.args[0] for c in mock_run.call_args_list if c.args[0][:2] == ["git", "rev-parse"]]
        assert ["git", "rev-parse", "--git-path", "FETCH_HEAD"] in probes, probes

    def test_inside_ttl_skips_fetch_and_emits_skip_line(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        marker = self._marker(tmp_path, age_seconds=180)
        with patch.object(quality_gate, "_run", side_effect=self._router(marker)) as mock_run:
            assert quality_gate._resolve_diff_base() == "origin/main"
        assert TestResolveDiffBase._fetch_calls(mock_run) == []
        err = capsys.readouterr().err
        assert "fetch skipped (origin/main fetched 3m ago)" in err, err

    def test_skip_line_renders_seconds_under_a_minute(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        marker = self._marker(tmp_path, age_seconds=12)
        with patch.object(quality_gate, "_run", side_effect=self._router(marker)):
            quality_gate._resolve_diff_base()
        assert "fetch skipped (origin/main fetched 12s ago)" in capsys.readouterr().err

    def test_outside_ttl_fetches(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        marker = self._marker(tmp_path, age_seconds=quality_gate._FETCH_TTL_SECONDS + 5)
        with patch.object(quality_gate, "_run", side_effect=self._router(marker)) as mock_run:
            assert quality_gate._resolve_diff_base() == "origin/main"
        assert len(TestResolveDiffBase._fetch_calls(mock_run)) == 1
        assert "fetch skipped" not in capsys.readouterr().err

    def test_missing_marker_fetches(self, tmp_path: Path) -> None:
        absent = tmp_path / "FETCH_HEAD"  # never created
        with patch.object(quality_gate, "_run", side_effect=self._router(absent)) as mock_run:
            assert quality_gate._resolve_diff_base() == "origin/main"
        assert len(TestResolveDiffBase._fetch_calls(mock_run)) == 1

    def test_rev_parse_failure_fetches(self) -> None:
        """A failing `--git-path` probe → fetch exactly as before the TTL."""
        with patch.object(quality_gate, "_run", side_effect=self._router(None)) as mock_run:
            assert quality_gate._resolve_diff_base() == "origin/main"
        assert len(TestResolveDiffBase._fetch_calls(mock_run)) == 1

    def test_empty_git_path_stdout_fetches(self) -> None:
        """A zero-rc probe with empty stdout is unusable — fetch."""
        router = TestResolveDiffBase._router({"origin/main": 0}, git_path=(0, "  \n"))
        with patch.object(quality_gate, "_run", side_effect=router) as mock_run:
            assert quality_gate._resolve_diff_base() == "origin/main"
        assert len(TestResolveDiffBase._fetch_calls(mock_run)) == 1

    def test_fetch_failure_warning_survives_the_ttl_path(self, capsys: pytest.CaptureFixture[str]) -> None:
        """AC9: on the fetch-taken path the S1 stale-base warning is unchanged."""

        def _side_effect(cmd: list[str], *_a, **_k) -> subprocess.CompletedProcess[str]:
            if cmd[:3] == ["git", "rev-parse", "--git-path"]:
                return _cp(1)
            if cmd[:2] == ["git", "fetch"]:
                return _cp(124, stderr="timed out after 15.0s")
            if cmd[:3] == ["git", "rev-parse", "--verify"] and cmd[3] == "origin/main":
                return _cp(0)
            if cmd[:2] == ["git", "merge-base"]:
                return _cp(0)
            return _cp(1)

        with patch.object(quality_gate, "_run", side_effect=_side_effect):
            assert quality_gate._resolve_diff_base() == "origin/main"
        assert "git fetch origin main` failed/timed out" in capsys.readouterr().err

    def test_unresolvable_base_after_a_skip_retries_with_the_fetch(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """AC9: if the base fails to resolve after a TTL-skipped fetch, retry
        ONCE with the fetch — the skip must never be the reason we give up."""
        marker = self._marker(tmp_path, age_seconds=60)
        state = {"fetched": False}

        def _side_effect(cmd: list[str], *_a, **_k) -> subprocess.CompletedProcess[str]:
            if cmd[:3] == ["git", "rev-parse", "--git-path"]:
                return _cp(0, stdout=str(marker))
            if cmd[:2] == ["git", "remote"]:
                return _cp(0, stdout="github")
            if cmd[:2] == ["git", "fetch"]:
                state["fetched"] = True
                return _cp(0)
            if cmd[:3] == ["git", "rev-parse", "--verify"]:
                # origin/main only becomes resolvable once the fetch has run.
                return _cp(0 if state["fetched"] and cmd[3] == "origin/main" else 1)
            if cmd[:2] == ["git", "rev-parse"]:
                return _cp(1)
            if cmd[:2] == ["git", "merge-base"]:
                return _cp(0)
            raise AssertionError(f"unexpected cmd {cmd!r}")

        with patch.object(quality_gate, "_run", side_effect=_side_effect) as mock_run:
            assert quality_gate._resolve_diff_base() == "origin/main"
        assert len(TestResolveDiffBase._fetch_calls(mock_run)) == 1, "exactly one retry fetch"
        err = capsys.readouterr().err
        assert "fetch skipped" in err, err

    def test_no_infinite_retry_when_the_fetch_cannot_help(self, tmp_path: Path) -> None:
        """The retry is bounded: an unresolvable base still returns None after
        exactly one extra fetch."""
        marker = self._marker(tmp_path, age_seconds=60)
        router = self._router(marker, rev_parse={"origin/main": 1, "main": 1}, upstream=(1, ""))
        with patch.object(quality_gate, "_run", side_effect=router) as mock_run:
            assert quality_gate._resolve_diff_base() is None
        assert len(TestResolveDiffBase._fetch_calls(mock_run)) == 1

    # --- A FAILED fetch must not read as freshness ---

    def test_zero_byte_marker_still_fetches(self, tmp_path: Path) -> None:
        """A failed fetch (offline / dropped VPN / hung remote) still bumps
        `FETCH_HEAD`'s mtime but TRUNCATES it to 0 bytes — verified against real
        git: rc=128, mtime advanced, size 0. Treating that as freshness
        suppressed the QS-276 S1 stale-base warning for the whole 10-minute
        window and never retried, even seconds after connectivity returned. The
        TTL would have turned an existing safety net OFF.
        """
        marker = self._marker(tmp_path, age_seconds=5, content="")
        with patch.object(quality_gate, "_run", side_effect=self._router(marker)) as mock_run:
            assert quality_gate._resolve_diff_base() == "origin/main"
        assert len(TestResolveDiffBase._fetch_calls(mock_run)) == 1

    def test_failed_fetch_warning_is_not_suppressed_on_the_next_run(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The consequence that actually bites: the S1 warning must keep firing
        run after run while the remote is unreachable."""
        marker = self._marker(tmp_path, age_seconds=5, content="")

        def _side_effect(cmd: list[str], *_a, **_k) -> subprocess.CompletedProcess[str]:
            if cmd[:3] == ["git", "rev-parse", "--git-path"]:
                return _cp(0, stdout=str(marker))
            if cmd[:2] == ["git", "remote"]:
                return _cp(0, stdout="github")
            if cmd[:2] == ["git", "fetch"]:
                return _cp(128, stderr="Could not read from remote repository.")
            if cmd[:3] == ["git", "rev-parse", "--verify"] and cmd[3] == "origin/main":
                return _cp(0)
            if cmd[:2] == ["git", "merge-base"]:
                return _cp(0)
            return _cp(1)

        with patch.object(quality_gate, "_run", side_effect=_side_effect):
            quality_gate._resolve_diff_base()
        assert "git fetch origin main` failed/timed out" in capsys.readouterr().err

    # --- Never skip in CI ---

    # --- The marker must record a MAIN fetch ---

    def test_marker_recording_another_branch_still_fetches(self, tmp_path: Path) -> None:
        """`FETCH_HEAD` records the last fetch of *anything*. `gh pr checkout
        <n>`, `git fetch origin <other-branch>`, a tag fetch from an editor
        plugin — each rewrites the marker without advancing `origin/main`. So a
        fresh mtime alone cannot support the claim that origin/main is fresh.
        Verified against real git: `git fetch origin other` writes
        `branch 'other' of …`.
        """
        marker = self._marker(tmp_path, age_seconds=1, content="cafe1234\t\tbranch 'other' of /tmp/up\n")
        with patch.object(quality_gate, "_run", side_effect=self._router(marker)) as mock_run:
            assert quality_gate._resolve_diff_base() == "origin/main"
        assert len(TestResolveDiffBase._fetch_calls(mock_run)) == 1

    def test_marker_recording_main_among_several_refs_skips(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A bare `git fetch origin` brings main down too and marks the other
        refs `not-for-merge`; that IS a legitimate skip. Verified format:
        `<sha>\\tnot-for-merge\\tbranch 'other' of …`."""
        marker = self._marker(
            tmp_path,
            age_seconds=30,
            content=("aaaa1111\t\tbranch 'main' of github\nbbbb2222\tnot-for-merge\tbranch 'other' of github\n"),
        )
        with patch.object(quality_gate, "_run", side_effect=self._router(marker)) as mock_run:
            assert quality_gate._resolve_diff_base() == "origin/main"
        assert TestResolveDiffBase._fetch_calls(mock_run) == []
        assert "fetch skipped" in capsys.readouterr().err

    def test_main_only_as_not_for_merge_still_counts(self, tmp_path: Path) -> None:
        """main can appear flagged `not-for-merge` (e.g. fetched while on another
        branch). The ref still came down, so the skip is legitimate."""
        marker = self._marker(tmp_path, age_seconds=30, content="aaaa1111\tnot-for-merge\tbranch 'main' of github\n")
        with patch.object(quality_gate, "_run", side_effect=self._router(marker)) as mock_run:
            quality_gate._resolve_diff_base()
        assert TestResolveDiffBase._fetch_calls(mock_run) == []

    def test_unreadable_marker_still_fetches(self, tmp_path: Path) -> None:
        """A directory where the marker should be (or any read error) is unknown."""
        weird = tmp_path / "FETCH_HEAD"
        weird.mkdir()
        with patch.object(quality_gate, "_run", side_effect=self._router(weird)) as mock_run:
            assert quality_gate._resolve_diff_base() == "origin/main"
        assert len(TestResolveDiffBase._fetch_calls(mock_run)) == 1

    # --- A future mtime is unknown, not fresh ---

    def test_future_mtime_still_fetches(self, tmp_path: Path) -> None:
        """`max(0.0, now - mtime)` turned an impossible timestamp into age 0.0,
        so the fetch was skipped for the ENTIRE duration of the skew, not for 10
        minutes. Reproduces on an NTP step, VM suspend/resume, dual boot, or a
        network share whose server clock runs ahead. `None` — the module's
        established "unknown, do not skip" convention — is the right answer."""
        marker = self._marker(tmp_path, age_seconds=-3600)  # one hour in the FUTURE
        with patch.object(quality_gate, "_run", side_effect=self._router(marker)) as mock_run:
            assert quality_gate._resolve_diff_base() == "origin/main"
        assert len(TestResolveDiffBase._fetch_calls(mock_run)) == 1

    # --- No duplicate NH2 warning on the retry ---

    def test_shallow_clone_warning_is_not_duplicated_by_the_retry(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Skip → ladder warns and returns None → fetch → ladder walks again.

        The NH2 "no merge-base with HEAD (shallow clone?)" line must be emitted
        ONCE PER CANDIDATE REF (two here: `origin/main` and `main`) — i.e. only
        on the first walk. Before the fix the retry walked the ladder again and
        printed all of them a second time, for four lines total.
        """
        marker = self._marker(tmp_path, age_seconds=60)
        router = self._router(
            marker,
            rev_parse={"origin/main": 0, "main": 0},
            reachable={"origin/main": 1, "main": 1},
            upstream=(1, ""),
        )
        with patch.object(quality_gate, "_run", side_effect=router):
            assert quality_gate._resolve_diff_base() is None
        err = capsys.readouterr().err
        assert err.count("no merge-base with HEAD") == 2, (
            f"expected one warning per candidate ref on the FIRST walk only; got:\n{err}"
        )


class TestRunTimeout:
    """`_run` (review-fix S1) surfaces a subprocess timeout as a non-zero result."""

    def test_timeout_returns_nonzero_completed_process(self) -> None:
        with patch.object(
            quality_gate.subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired(cmd=["git", "fetch"], timeout=5.0),
        ):
            result = quality_gate._run(["git", "fetch"], timeout=5.0)
        assert result.returncode == 124
        assert "timed out" in result.stderr

    def test_timeout_is_forwarded_to_subprocess_run(self) -> None:
        with patch.object(quality_gate.subprocess, "run", return_value=_cp(0)) as mock_run:
            quality_gate._run(["git", "status"], timeout=3.0)
        assert mock_run.call_args.kwargs.get("timeout") == 3.0

    def test_run_pins_utf8_replace_decoding(self) -> None:
        """review-fix SF1: _run must decode as utf-8/replace, not the locale codec."""
        with patch.object(quality_gate.subprocess, "run", return_value=_cp(0)) as mock_run:
            quality_gate._run(["git", "status"])
        assert mock_run.call_args.kwargs.get("encoding") == "utf-8"
        assert mock_run.call_args.kwargs.get("errors") == "replace"

    def test_run_decodes_non_ascii_output_without_crashing(self) -> None:
        """review-fix SF1: real non-ASCII subprocess output round-trips, never raises.

        review-fix MF1 (#04): use `sys.executable` (always present) rather
        than `VENV_PYTHON` (absent on CI runners) so this real-subprocess
        test runs everywhere — `_run` is interpreter-agnostic.
        """
        result = quality_gate._run([sys.executable, "-c", "import sys; sys.stdout.write('café—✓ déjà')"])
        assert result.returncode == 0
        assert "café" in result.stdout and "déjà" in result.stdout

    def test_missing_executable_returns_127(self) -> None:
        """review-fix MF1 (#04): a missing interpreter degrades to rc 127, not a raised FileNotFoundError."""
        with patch.object(quality_gate.subprocess, "run", side_effect=FileNotFoundError("no such file")):
            result = quality_gate._run(["/nonexistent/venv/bin/python", "-c", "pass"])
        assert result.returncode == 127
        assert "no such file" in result.stderr

    def test_timeout_whitespace_only_stderr_has_no_leading_blank(self) -> None:
        """review-fix SF-C (#04): whitespace-only stderr must not inject a leading blank line."""
        with patch.object(
            quality_gate.subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired(cmd=["x"], timeout=5.0, output="", stderr="   \n  "),
        ):
            result = quality_gate._run(["x"], timeout=5.0)
        assert result.stderr == "timed out after 5.0s"  # not "...\ntimed out..."

    def test_timeout_preserves_partial_output(self) -> None:
        """review-fix NH1: partial stdout/stderr captured before the timeout is retained."""
        with patch.object(
            quality_gate.subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired(cmd=["x"], timeout=5.0, output="partial out", stderr="partial err"),
        ):
            result = quality_gate._run(["x"], timeout=5.0)
        assert result.returncode == 124
        assert result.stdout == "partial out"
        assert "partial err" in result.stderr
        assert "timed out" in result.stderr  # the timeout marker is still appended

    def test_timeout_decodes_bytes_partial_output(self) -> None:
        """review-fix NH1: bytes partial output is decoded utf-8/replace."""
        with patch.object(
            quality_gate.subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired(cmd=["x"], timeout=5.0, output=b"caf\xc3\xa9"),
        ):
            result = quality_gate._run(["x"], timeout=5.0)
        assert result.stdout == "café"


class TestEnsureTestmonDbSafe:
    """`_ensure_testmon_db_safe` deletes only a non-SQLite `.testmondata`."""

    def test_absent_is_noop(self, tmp_path: Path) -> None:
        db = tmp_path / ".testmondata"
        with patch.object(quality_gate, "TESTMON_DATA", db):
            quality_gate._ensure_testmon_db_safe()  # must not raise
        assert not db.exists()

    def test_ensure_safe_removes_orphan_sidecars_when_primary_absent(self, tmp_path: Path) -> None:
        """QS-283 A2 (AC#2): primary `.testmondata` gone but `-wal`/`-shm`
        linger (a run killed mid-`_purge_testmon_db`, which unlinks the primary
        first). Without cleanup, testmon reopens an empty DB against the stale
        WAL and selects `0 tests`. `_ensure_testmon_db_safe` must unlink the
        orphan sidecars so the next run rebuilds cleanly (select-all)."""
        db = tmp_path / ".testmondata"  # absent (never created)
        wal = tmp_path / ".testmondata-wal"
        wal.write_bytes(b"orphan-wal")
        shm = tmp_path / ".testmondata-shm"
        shm.write_bytes(b"orphan-shm")
        with patch.object(quality_gate, "TESTMON_DATA", db):
            quality_gate._ensure_testmon_db_safe()
        assert not db.exists()
        assert not wal.exists() and not shm.exists(), "orphan WAL/SHM sidecars must be removed"

    def test_ensure_safe_absent_primary_no_sidecars_is_noop(self, tmp_path: Path) -> None:
        """QS-283 A2: absent primary with NO sidecars must not raise (the
        ordinary first-ever-run case); `missing_ok=True` tolerates it."""
        db = tmp_path / ".testmondata"
        with patch.object(quality_gate, "TESTMON_DATA", db):
            quality_gate._ensure_testmon_db_safe()  # must not raise
        assert not db.exists()

    def test_valid_sqlite_matching_schema_is_kept(self, tmp_path: Path) -> None:
        db = tmp_path / ".testmondata"
        conn = sqlite3.connect(str(db))
        conn.execute("CREATE TABLE t (x)")
        conn.execute("PRAGMA user_version = 14")
        conn.commit()
        conn.close()
        with (
            patch.object(quality_gate, "TESTMON_DATA", db),
            # QS-278 #01-1: matching schema → valid incremental baseline → kept.
            patch.object(quality_gate, "_testmon_schema_version", return_value=14),
        ):
            quality_gate._ensure_testmon_db_safe()
        assert db.exists(), "a valid, schema-matching SQLite DB must be preserved"

    def test_schema_version_mismatch_is_removed_with_sidecars(self, tmp_path: Path) -> None:
        """QS-278 #01-1: testmon rebuilds in place on a `user_version` mismatch,
        leaving the file present. We must purge it (and its WAL/SHM sidecars)
        so the select-all run resets the accumulated `--cov-append` coverage."""
        db = tmp_path / ".testmondata"
        conn = sqlite3.connect(str(db))
        conn.execute("PRAGMA user_version = 13")  # stale (testmon expects 14)
        conn.commit()
        conn.close()
        wal = tmp_path / ".testmondata-wal"
        wal.write_bytes(b"stale-wal")
        shm = tmp_path / ".testmondata-shm"
        shm.write_bytes(b"stale-shm")
        with (
            patch.object(quality_gate, "TESTMON_DATA", db),
            patch.object(quality_gate, "_testmon_schema_version", return_value=14),
        ):
            quality_gate._ensure_testmon_db_safe()
        assert not db.exists(), "a schema-mismatched .testmondata must be purged"
        assert not wal.exists() and not shm.exists(), "WAL/SHM sidecars must be purged too"

    def test_unknown_schema_version_keeps_db(self, tmp_path: Path) -> None:
        """QS-278 #01-1: when the expected schema can't be probed (testmon not
        importable), fall back to leaving a readable DB intact, not purging."""
        db = tmp_path / ".testmondata"
        conn = sqlite3.connect(str(db))
        conn.execute("PRAGMA user_version = 7")
        conn.commit()
        conn.close()
        with (
            patch.object(quality_gate, "TESTMON_DATA", db),
            patch.object(quality_gate, "_testmon_schema_version", return_value=None),
        ):
            quality_gate._ensure_testmon_db_safe()
        assert db.exists(), "an unknown expected schema must not trigger a purge"

    def test_corrupt_db_is_removed_with_sidecars(self, tmp_path: Path) -> None:
        """QS-278 #01-2: a corrupt DB AND its orphaned WAL/SHM sidecars are purged."""
        db = tmp_path / ".testmondata"
        db.write_bytes(b"this is not a sqlite database")
        wal = tmp_path / ".testmondata-wal"
        wal.write_bytes(b"orphan-wal")
        shm = tmp_path / ".testmondata-shm"
        shm.write_bytes(b"orphan-shm")
        with patch.object(quality_gate, "TESTMON_DATA", db):
            quality_gate._ensure_testmon_db_safe()
        assert not db.exists(), "corrupt .testmondata must be removed to force select-all"
        assert not wal.exists() and not shm.exists(), "orphaned WAL/SHM sidecars must be removed"

    def test_unlink_missing_safe_when_db_vanishes(self, tmp_path: Path) -> None:
        """review-fix N6: the file disappearing between probe and unlink must not raise."""
        db = tmp_path / ".testmondata"
        db.write_bytes(b"corrupt")

        def _boom(*_a: object, **_k: object) -> None:
            db.unlink()  # simulate a concurrent run removing it first
            raise sqlite3.DatabaseError("file is not a database")

        with (
            patch.object(quality_gate, "TESTMON_DATA", db),
            patch.object(quality_gate.sqlite3, "connect", side_effect=_boom),
        ):
            quality_gate._ensure_testmon_db_safe()  # must NOT raise FileNotFoundError
        assert not db.exists()

    def test_locked_but_valid_db_is_preserved(self, tmp_path: Path) -> None:
        """review-fix SF1: 'database is locked' (OperationalError) must NOT delete a valid baseline.

        OperationalError is a subclass of DatabaseError, so the corruption
        probe would otherwise wipe a recoverable DB that is merely busy
        with a concurrent --seed-testmon/--impacted run.
        """
        db = tmp_path / ".testmondata"
        db.write_bytes(b"placeholder-valid-baseline")

        def _locked(*_a: object, **_k: object) -> None:
            raise sqlite3.OperationalError("database is locked")

        with (
            patch.object(quality_gate, "TESTMON_DATA", db),
            patch.object(quality_gate.sqlite3, "connect", side_effect=_locked),
        ):
            quality_gate._ensure_testmon_db_safe()
        assert db.exists(), "a locked-but-valid .testmondata must be left intact"


class TestBuildImpactedCmds:
    """Pure argv builders for the `--impacted` seam."""

    def test_testmon_cmd_shape_without_xdist(self) -> None:
        with patch.object(quality_gate, "_pytest_workers", return_value=None):
            cmd = quality_gate._build_testmon_cmd()
        assert cmd[:4] == [quality_gate.VENV_PYTHON, "-m", "pytest", "--testmon"]
        assert f"--cov={quality_gate.SRC_DIR}" in cmd
        # QS-278: coverage accumulates across inner-loop runs so a 0/partial
        # testmon reselection still covers every line changed vs origin/main.
        assert "--cov-append" in cmd
        # Empty --cov-report= must precede the xml report (clears pytest.ini).
        assert cmd.index("--cov-report=") < cmd.index(f"--cov-report=xml:{quality_gate.COVERAGE_XML}")
        assert "--cov-fail-under=100" not in cmd  # verdict is diff-cover's job
        assert "-n" not in cmd
        # review-fix MF1: the self-test file is excluded BY PATH, not by the
        # shared `integration` marker (domain integration tests cover
        # production code and must stay selected).
        assert f"--ignore={quality_gate.TESTS_DIR / 'test_quality_gate.py'}" in cmd

    def test_testmon_cmd_does_not_deselect_integration_marker(self) -> None:
        """review-fix MF1: must NOT carry `-m "not integration"` — that dropped domain coverage.

        review-fix MF1 (#04): patch `_pytest_workers` so this argv unit test
        never reaches the real `VENV_PYTHON` xdist probe (absent on CI).
        """
        with patch.object(quality_gate, "_pytest_workers", return_value=None):
            cmd = quality_gate._build_testmon_cmd()
        assert "not integration" not in cmd
        assert "-m" not in cmd[3:]  # no marker filter beyond `python -m pytest`

    def test_testmon_cmd_ignores_only_the_selftest_file_and_the_harness(self) -> None:
        """review-fix MF1: the testmon self-tests; QS-547: `tests/qs`, which has its own pass. Nothing else."""
        with patch.object(quality_gate, "_pytest_workers", return_value=None):
            cmd = quality_gate._build_testmon_cmd()
        ignores = [a for a in cmd if a.startswith("--ignore=")]
        assert ignores == [f"--ignore={quality_gate.TESTS_DIR / 'test_quality_gate.py'}", "--ignore=tests/qs"]
        assert not [arg for arg in cmd if not arg.startswith("-") and "tests/qs" in arg]

    def test_testmon_cmd_ends_with_the_shared_tail(self) -> None:
        """Review F-010: the product pass and the harness passes take their progress and worker flags from one place."""
        with patch.object(quality_gate, "_pytest_workers", return_value="auto"):
            cmd = quality_gate._build_testmon_cmd()
            tail = quality_gate._testmon_cmd_tail()
        assert cmd[-len(tail) :] == tail

    def test_testmon_cmd_adds_workers_with_xdist(self) -> None:
        with patch.object(quality_gate, "_pytest_workers", return_value="auto"):
            cmd = quality_gate._build_testmon_cmd()
        assert cmd[cmd.index("-n") + 1] == "auto"

    def test_diff_cover_cmd(self) -> None:
        cmd = quality_gate._build_diff_cover_cmd("origin/main")
        assert cmd == [
            *quality_gate._DIFF_COVER_CMD,
            str(quality_gate.COVERAGE_XML),
            "--compare-branch=origin/main",
            # review-fix SF-A (#04): untracked new files must count as changes.
            "--include-untracked",
            "--fail-under=100",
        ]


class TestCheckImpacted:
    """`check_impacted` orchestrator + exit-code mapping (mocked seam)."""

    @pytest.fixture(autouse=True)
    def _testmon_db_present(self, tmp_path_factory: pytest.TempPathFactory):
        """QS-278: by default point `TESTMON_DATA` at an existing file so the
        fresh-baseline branch (which resets the real `.coverage` via
        `--cov-append`) never fires against the real FS during these
        mocked-seam tests. Dedicated tests below re-patch it to exercise the
        branch explicitly.

        QS-283 A1: also point `COVERAGE_DATA` at a tmp file so the orphan-shard
        glob `check_impacted` now runs at the top can never reap the real
        repo's `.coverage.*` shards mid-suite."""
        root = tmp_path_factory.mktemp("tmdb")
        db = root / ".testmondata"
        _testmon_db(db)
        with (
            patch.object(quality_gate, "TESTMON_DATA", db),
            patch.object(quality_gate, "COVERAGE_DATA", root / ".coverage"),
        ):
            yield

    def test_tooling_missing_returns_3(self) -> None:
        with patch.object(quality_gate, "_impacted_tooling_available", return_value=False):
            assert quality_gate.check_impacted() == 3

    def test_no_base_warns_and_passes(self) -> None:
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            _patch_early_exit(),
            patch.object(quality_gate, "_resolve_diff_base", return_value=None),
        ):
            assert quality_gate.check_impacted() == 0

    def test_selected_tests_fail_returns_1(self) -> None:
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            _patch_early_exit(),
            patch.object(quality_gate, "_resolve_diff_base", return_value="origin/main"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            # Isolate _run to the diff-cover call: the cmd builder probes
            # xdist via _run, so stub it (it is unit-tested separately).
            patch.object(quality_gate, "_build_testmon_cmd", return_value=["pytest"]),
            patch.object(quality_gate, "_stream_pytest", return_value={"name": "pytest", "passed": False}),
            patch.object(quality_gate, "_run") as mock_run,
        ):
            assert quality_gate.check_impacted() == 1
        mock_run.assert_not_called()  # diff-cover never runs if tests failed

    def test_diff_coverage_below_100_returns_1(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        xml = tmp_path / "coverage.xml"
        absent_db = tmp_path / ".testmondata"  # never created → select-all, no self-heal

        def _emit_xml(*_a: object, **_k: object) -> dict:
            xml.write_text("<coverage/>")  # simulate pytest-cov writing a fresh report
            return {"name": "pytest", "passed": True}

        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            _patch_early_exit(),
            patch.object(quality_gate, "_resolve_diff_base", return_value="origin/main"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            # QS-283 A4: an absent DB → select-all (was_incremental False), so a
            # changed-line FAIL is ground truth and the self-heal retry is skipped.
            patch.object(quality_gate, "TESTMON_DATA", absent_db),
            patch.object(quality_gate, "_reset_coverage_data"),
            patch.object(quality_gate, "COVERAGE_XML", xml),
            patch.object(quality_gate, "_build_testmon_cmd", return_value=["pytest"]),
            patch.object(quality_gate, "_stream_pytest", side_effect=_emit_xml),
            patch.object(quality_gate, "_run", return_value=_cp(1, stdout="Coverage: 50%", stderr="fail")),
        ):
            assert quality_gate.check_impacted() == 1
        err = capsys.readouterr().err
        assert "changed lines <100% covered" in err
        # review-fix S5: failure points at a reseed when the baseline may be stale.
        assert "--seed-testmon" in err

    def test_diff_cover_timeout_returns_1_with_distinct_verdict(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """review-fix SF2 (#03): a timed-out diff-cover (124) reports a timeout, not a coverage verdict."""
        xml = tmp_path / "coverage.xml"

        def _emit_xml(*_a: object, **_k: object) -> dict:
            xml.write_text("<coverage/>")
            return {"name": "pytest", "passed": True}

        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            _patch_early_exit(),
            patch.object(quality_gate, "_resolve_diff_base", return_value="origin/main"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "COVERAGE_XML", xml),
            patch.object(quality_gate, "_build_testmon_cmd", return_value=["pytest"]),
            patch.object(quality_gate, "_stream_pytest", side_effect=_emit_xml),
            patch.object(quality_gate, "_run", return_value=_cp(124, stderr="timed out after 60.0s")),
        ):
            assert quality_gate.check_impacted() == 1
        err = capsys.readouterr().err
        assert "diff-cover timed out" in err
        assert "changed lines <100%" not in err

    def test_missing_coverage_xml_returns_1(self, tmp_path: Path) -> None:
        """review-fix N7: if pytest-cov fails to emit coverage.xml, fail loudly (don't diff-cover a stale file)."""
        missing = tmp_path / "coverage.xml"  # never created
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            _patch_early_exit(),
            patch.object(quality_gate, "_resolve_diff_base", return_value="origin/main"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "COVERAGE_XML", missing),
            patch.object(quality_gate, "_build_testmon_cmd", return_value=["pytest"]),
            patch.object(quality_gate, "_stream_pytest", return_value={"name": "pytest", "passed": True}),
            patch.object(quality_gate, "_run") as mock_run,
        ):
            assert quality_gate.check_impacted() == 1
        mock_run.assert_not_called()  # diff-cover never runs without a coverage report

    def test_pass_returns_0(self, tmp_path: Path) -> None:
        xml = tmp_path / "coverage.xml"

        def _emit_xml(*_a: object, **_k: object) -> dict:
            xml.write_text("<coverage/>")  # fresh report, written AFTER the SF1 pre-delete
            return {"name": "pytest", "passed": True}

        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            _patch_early_exit(),
            patch.object(quality_gate, "_resolve_diff_base", return_value="origin/main"),
            patch.object(quality_gate, "_ensure_testmon_db_safe") as mock_safe,
            patch.object(quality_gate, "COVERAGE_XML", xml),
            patch.object(quality_gate, "_build_testmon_cmd", return_value=["pytest"]),
            patch.object(quality_gate, "_stream_pytest", side_effect=_emit_xml),
            patch.object(quality_gate, "_run", return_value=_cp(0, stdout="Coverage: 100%")) as mock_run,
        ):
            assert quality_gate.check_impacted() == 0
        mock_safe.assert_called_once()
        dc_cmd = mock_run.call_args.args[0]
        assert "--compare-branch=origin/main" in dc_cmd
        # review-fix NH1: the diff-cover subprocess is bounded by a timeout.
        assert mock_run.call_args.kwargs.get("timeout") == quality_gate._DIFF_COVER_TIMEOUT_SECONDS

    def test_stale_coverage_xml_cleared_so_emission_failure_fails(self, tmp_path: Path) -> None:
        """review-fix SF1 (#05): a stale coverage.xml must not mask a pytest-cov emission failure.

        A previous run's report is present, but this run's (mocked) pytest
        does NOT emit a fresh one. The pre-run unlink + exists-guard must
        still FAIL (return 1) and never run diff-cover against stale data.
        """
        xml = tmp_path / "coverage.xml"
        xml.write_text("<coverage>STALE from a previous run</coverage>")
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            _patch_early_exit(),
            patch.object(quality_gate, "_resolve_diff_base", return_value="origin/main"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "COVERAGE_XML", xml),
            patch.object(quality_gate, "_build_testmon_cmd", return_value=["pytest"]),
            # pytest runs but does NOT (re)write coverage.xml this time.
            patch.object(quality_gate, "_stream_pytest", return_value={"name": "pytest", "passed": True}),
            patch.object(quality_gate, "_run") as mock_run,
        ):
            assert quality_gate.check_impacted() == 1
        assert not xml.exists(), "the stale coverage.xml must have been cleared before the run"
        mock_run.assert_not_called()  # diff-cover never scores against a stale report

    def test_fresh_baseline_resets_accumulated_coverage(self, tmp_path: Path) -> None:
        """QS-278: an absent `.testmondata` (testmon about to select ALL tests)
        resets the accumulated `--cov-append` coverage data before the run."""
        xml = tmp_path / "coverage.xml"
        absent_db = tmp_path / ".testmondata"  # never created

        def _emit_xml(*_a: object, **_k: object) -> dict:
            xml.write_text("<coverage/>")
            return {"name": "pytest", "passed": True}

        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            _patch_early_exit(),
            patch.object(quality_gate, "_resolve_diff_base", return_value="origin/main"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "TESTMON_DATA", absent_db),
            patch.object(quality_gate, "COVERAGE_XML", xml),
            patch.object(quality_gate, "_reset_coverage_data") as mock_reset,
            patch.object(quality_gate, "_build_testmon_cmd", return_value=["pytest"]),
            patch.object(quality_gate, "_stream_pytest", side_effect=_emit_xml),
            patch.object(quality_gate, "_run", return_value=_cp(0, stdout="Coverage: 100%")),
        ):
            assert quality_gate.check_impacted() == 0
        mock_reset.assert_called_once()

    def test_existing_baseline_keeps_accumulated_coverage(self, tmp_path: Path) -> None:
        """QS-278: when `.testmondata` exists, coverage accumulation is
        intentional — the reset must NOT fire (so a 0/partial reselection
        keeps prior runs' coverage of changed-vs-origin lines)."""
        xml = tmp_path / "coverage.xml"
        present_db = tmp_path / ".testmondata"
        _testmon_db(present_db)

        def _emit_xml(*_a: object, **_k: object) -> dict:
            xml.write_text("<coverage/>")
            return {"name": "pytest", "passed": True}

        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            _patch_early_exit(),
            patch.object(quality_gate, "_resolve_diff_base", return_value="origin/main"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "TESTMON_DATA", present_db),
            patch.object(quality_gate, "COVERAGE_XML", xml),
            patch.object(quality_gate, "_reset_coverage_data") as mock_reset,
            patch.object(quality_gate, "_build_testmon_cmd", return_value=["pytest"]),
            patch.object(quality_gate, "_stream_pytest", side_effect=_emit_xml),
            patch.object(quality_gate, "_run", return_value=_cp(0, stdout="Coverage: 100%")),
        ):
            assert quality_gate.check_impacted() == 0
        mock_reset.assert_not_called()


class TestChangeSet:
    """`_change_set` against REAL git.

    With `untracked=True` it must return a genuine SUPERSET of the paths
    diff-cover would consider, or the non-`.py` early exit becomes a false
    PASS. It is exercised against throwaway repos rather than mocks because
    the claim under test is about git's diff semantics, not about our
    control flow. It resolves the base itself, so one patch of `_change_set`
    silences every git call of a `check_impacted` test.
    """

    @staticmethod
    def _git(repo: Path, *args: str) -> str:
        return subprocess.run(["git", *args], cwd=str(repo), check=True, capture_output=True, text=True).stdout

    @pytest.fixture
    def repo(self, tmp_path: Path) -> Path:
        """A repo on branch `feature`, forked from `main`, with one doc edit."""
        repo = tmp_path / "repo"
        (repo / "docs").mkdir(parents=True)
        (repo / "docs" / "a.md").write_text("base\n")
        (repo / "mod.py").write_text("A = 1\n")
        self._git(repo, "init", "-q", "-b", "main")
        self._git(repo, "config", "user.email", "t@t.co")
        self._git(repo, "config", "user.name", "t")
        self._git(repo, "add", "-A")
        self._git(repo, "commit", "-qm", "base")
        self._git(repo, "checkout", "-qb", "feature")
        (repo / "docs" / "a.md").write_text("edited\n")
        return repo

    def _paths(self, repo: Path) -> list[str] | None:
        with patch.object(quality_gate, "REPO_ROOT", repo):
            return quality_gate._change_set(untracked=True)

    @staticmethod
    def _has_py(paths: list[str] | None) -> bool:
        assert paths is not None
        return any(p.endswith(".py") for p in paths)

    def test_doc_only_change_has_no_python(self, repo: Path) -> None:
        paths = self._paths(repo)
        assert paths == ["docs/a.md"], paths

    def test_untracked_py_defeats_the_exit(self, repo: Path) -> None:
        (repo / "brand_new.py").write_text("def f():\n    return 1\n")
        assert self._has_py(self._paths(repo))

    def test_staged_only_py_defeats_the_exit(self, repo: Path) -> None:
        (repo / "mod.py").write_text("A = 2\n")
        self._git(repo, "add", "mod.py")
        assert self._has_py(self._paths(repo))

    def test_unstaged_only_py_defeats_the_exit(self, repo: Path) -> None:
        (repo / "mod.py").write_text("A = 2\n")
        assert self._has_py(self._paths(repo))

    def test_committed_only_py_defeats_the_exit(self, repo: Path) -> None:
        (repo / "mod.py").write_text("A = 2\n")
        self._git(repo, "add", "-A")
        self._git(repo, "commit", "-qm", "code")
        assert self._has_py(self._paths(repo))

    def test_deleted_py_defeats_the_exit(self, repo: Path) -> None:
        self._git(repo, "rm", "-q", "mod.py")
        assert self._has_py(self._paths(repo))

    def test_py_matching_mains_content_defeats_the_exit(self, repo: Path) -> None:
        """The merge-base case — the false-PASS hole a two-dot diff would open.

        The branch changes `mod.py`, and main independently lands the SAME
        content (cherry-pick / squash-merge already merged). `git diff
        <main-tip>` sees identical content and lists nothing, while diff-cover's
        three-dot `main...HEAD` range DOES score those lines.
        """
        (repo / "mod.py").write_text("A = 2\n")
        self._git(repo, "add", "-A")
        self._git(repo, "commit", "-qm", "feature change")
        self._git(repo, "checkout", "-q", "main")
        (repo / "mod.py").write_text("A = 2\n")
        self._git(repo, "add", "-A")
        self._git(repo, "commit", "-qm", "same content on main")
        self._git(repo, "checkout", "-q", "feature")

        # Contrast: the rejected two-dot form is blind to the .py here.
        assert "mod.py" not in self._git(repo, "diff", "--name-only", "main")
        # The three-dot range diff-cover uses is NOT blind.
        assert "mod.py" in self._git(repo, "diff", "--name-only", "main...HEAD")
        # So neither is our merge-base-based helper.
        assert self._has_py(self._paths(repo))

    def test_branch_behind_main_still_early_exits(self, repo: Path) -> None:
        """The other hole a two-dot diff would open: main's OWN `.py` commits
        would appear in `git diff main`, so a branch even slightly behind main
        could never early-exit — the feature would be dead on arrival."""
        self._git(repo, "add", "-A")
        self._git(repo, "commit", "-qm", "doc edit")
        self._git(repo, "checkout", "-q", "main")
        (repo / "other.py").write_text("B = 1\n")
        self._git(repo, "add", "-A")
        self._git(repo, "commit", "-qm", "main advances")
        self._git(repo, "checkout", "-q", "feature")

        # Contrast: two-dot drags in main's own new .py.
        assert "other.py" in self._git(repo, "diff", "--name-only", "main")
        # Merge-base scoping keeps the change set ours alone.
        assert self._paths(repo) == ["docs/a.md"]

    # --- Core.quotePath must not fail the exit OPEN ---

    NON_ASCII_PY = "tests/test_données.py"

    def test_non_ascii_tracked_py_defeats_the_exit(self, repo: Path) -> None:
        """`core.quotePath` defaults to TRUE, so `git diff --name-only` emits
        `"tests/test_donn\\303\\251es.py"` — C-quoted, WITH surrounding double
        quotes. That string does not end in `.py`, so the only Python file in
        the change set became invisible and the gate returned 0 having run
        NOTHING: a silent fail-OPEN in the one function whose contract is
        fail-closed. NUL-delimited output removes the whole quoting class.
        """
        (repo / "tests").mkdir()
        (repo / self.NON_ASCII_PY).write_text("def f():\n    return 1\n")
        self._git(repo, "add", "-A")
        self._git(repo, "commit", "-qm", "non-ascii py")
        paths = self._paths(repo)
        assert paths is not None
        assert self.NON_ASCII_PY in paths, paths
        assert not any(p.startswith('"') for p in paths), f"C-quoted path leaked: {paths!r}"
        assert self._has_py(paths)

    def test_non_ascii_untracked_py_defeats_the_exit(self, repo: Path) -> None:
        """`git ls-files --others` quotes too, so the untracked half needs `-z`
        just as much as the diff half."""
        (repo / "tests").mkdir()
        (repo / self.NON_ASCII_PY).write_text("def f():\n    return 1\n")
        paths = self._paths(repo)
        assert paths is not None
        assert self.NON_ASCII_PY in paths, paths
        assert self._has_py(paths)

    def test_quote_path_is_actually_on_in_this_repo(self, repo: Path) -> None:
        """Pin the premise: if git ever changed its default, or the repo set
        `core.quotePath=false`, the two tests above would pass vacuously and
        stop guarding anything."""
        (repo / "tests").mkdir()
        (repo / self.NON_ASCII_PY).write_text("x = 1\n")
        quoted = self._git(repo, "ls-files", "--others", "--exclude-standard")
        assert "\\303\\251" in quoted, (
            f"expected C-quoted output from plain git (proving -z is load-bearing); got {quoted!r}"
        )

    def test_path_with_a_literal_newline_defeats_the_exit(self, repo: Path) -> None:
        """Why `-z` rather than `-c core.quotePath=false`: the latter still
        breaks on a path containing a literal newline, which splits into two
        bogus fields."""
        weird = "tests/we\nird.py"
        (repo / "tests").mkdir()
        (repo / weird).write_text("y = 1\n")
        paths = self._paths(repo)
        assert paths is not None
        assert weird in paths, paths
        assert self._has_py(paths)

    # --- Union the committed range ---

    def test_py_reverted_in_the_worktree_defeats_the_exit(self, repo: Path) -> None:
        """`git diff <mb>` compares the merge-base tree to the WORKING tree, so
        a `.py` changed in a branch COMMIT but restored to merge-base content in
        the worktree vanished from it — while diff-cover's three-dot
        `base...HEAD` still scores that commit's added lines. The exit fired and
        returned 0 on a change set diff-cover would very likely have FAILed.
        """
        (repo / "mod.py").write_text("A = 1\n\n\ndef added():\n    return 2\n")
        self._git(repo, "add", "-A")
        self._git(repo, "commit", "-qm", "add a function")
        # Restore merge-base content in the worktree only (commit still has it).
        (repo / "mod.py").write_text("A = 1\n")

        # Premise: the working-tree diff alone is blind here...
        assert "mod.py" not in self._git(repo, "diff", "--name-only", "main")
        # ...while the range diff-cover actually uses is not.
        assert "mod.py" in self._git(repo, "diff", "--name-only", "main...HEAD")
        # So the union must see it.
        assert self._has_py(self._paths(repo))

    def test_staged_py_reverted_in_the_worktree_defeats_the_exit(self, repo: Path) -> None:
        """The INDEX is invisible to the other three rungs.

        `git diff <mb>` bypasses the index, `git diff <mb> HEAD` sees only
        commits, and `ls-files --others` only untracked files. So a `.py` whose
        STAGED content differs from the merge-base while its WORKTREE content
        equals it appears in none of them — yet diff-cover scores it
        (`GitDiffReporter` is built with `ignore_staged=False`, so
        `git diff --cached -U0` is in its range) and, worse, it is exactly what
        the `git commit` immediately after this pre-commit gate will land.

        Same trigger class via `git apply --cached`, or `git add -p` followed by
        `git restore --source=HEAD --worktree <file>`.
        """
        mb = self._git(repo, "merge-base", "main", "HEAD").strip()
        (repo / "mod.py").write_text("A = 2\n")
        self._git(repo, "add", "mod.py")
        # Revert the WORKTREE to merge-base content, leaving the index changed —
        # one of the real trigger sequences (`git add -p` then restore).
        self._git(repo, "restore", "--source", mb, "--worktree", "mod.py")
        assert (repo / "mod.py").read_text() == "A = 1\n"

        # Premise: none of the other three rungs can see it.
        assert "mod.py" not in self._git(repo, "diff", "--name-only", mb)
        assert "mod.py" not in self._git(repo, "diff", "--name-only", mb, "HEAD")
        assert "mod.py" not in self._git(repo, "ls-files", "--others", "--exclude-standard")
        # ...while what `git commit` would land plainly contains it.
        assert "mod.py" in self._git(repo, "diff", "--cached", "--name-only", mb)

        paths = self._paths(repo)
        assert paths is not None
        assert "mod.py" in paths, paths
        assert self._has_py(paths)

    def test_untracked_files_are_listed_only_on_request(self, repo: Path) -> None:
        """The lane check and CI's doc-drift job judge what CI can see."""
        (repo / "scratch.py").write_text("X = 1\n")
        (repo / "mod.py").write_text("A = 2\n")
        with patch.object(quality_gate, "REPO_ROOT", repo):
            tracked = quality_gate._change_set(untracked=False)
        assert tracked == ["docs/a.md", "mod.py"]
        assert self._paths(repo) == ["docs/a.md", "mod.py", "scratch.py"]

    def test_committed_range_is_unioned_not_substituted(self, repo: Path) -> None:
        """The committed range is an ADDITION: a worktree-only edit that was
        never committed must still be reported."""
        (repo / "unstaged.py").write_text("Z = 1\n")
        self._git(repo, "add", "unstaged.py")
        paths = self._paths(repo)
        assert paths is not None
        assert "unstaged.py" in paths, paths

    def test_prefers_origin_main_over_local_main(self, repo: Path) -> None:
        """Base ladder rung 1. `origin/main` is created as a real remote-tracking
        ref pointing at the fork point, so a resolvable `origin/main` is used."""
        head = self._git(repo, "rev-parse", "main").strip()
        self._git(repo, "update-ref", "refs/remotes/origin/main", head)
        with patch.object(quality_gate, "_run", wraps=quality_gate._run) as spy:
            self._paths(repo)
        verified = [c.args[0][3] for c in spy.call_args_list if c.args[0][:3] == ["git", "rev-parse", "--verify"]]
        assert verified == ["origin/main"], verified

    @pytest.mark.parametrize(
        "failing",
        [
            ("git", "rev-parse", "--verify"),
            ("git", "merge-base"),
            ("git", "diff", "--name-only", "-z"),
            ("git", "ls-files"),
        ],
        ids=["base", "merge-base", "diff", "ls-files"],
    )
    def test_fail_closed_on_any_git_failure(self, failing: tuple[str, ...]) -> None:
        """AC2: a non-zero return from ANY git call → None → no exit.

        `_get_changed_files` silently drops failed calls; copying that here
        would convert a git failure into a false PASS.

        The two `git diff` rungs are both covered by the `diff` id, which
        matches either invocation; the index rung has its own case below.
        """
        prefix = list(failing)

        def _side_effect(cmd: list[str], *_a, **_k) -> subprocess.CompletedProcess[str]:
            if cmd[: len(prefix)] == prefix:
                return _cp(128, stderr="fatal: git said no")
            if cmd[:2] == ["git", "merge-base"]:
                return _cp(0, stdout="deadbeef\n")
            return _cp(0, stdout="")

        with patch.object(quality_gate, "_run", side_effect=_side_effect):
            assert quality_gate._change_set(untracked=True) is None

    def test_fail_closed_when_only_the_committed_range_fails(self) -> None:
        """The NEW call must fail closed on its own,
        not merely be covered by a prefix that also matches the older one."""

        def _side_effect(cmd: list[str], *_a, **_k) -> subprocess.CompletedProcess[str]:
            if cmd[:2] == ["git", "merge-base"]:
                return _cp(0, stdout="deadbeef\n")
            # The committed range is the only diff with a trailing "HEAD".
            if cmd[:2] == ["git", "diff"] and cmd[-1] == "HEAD":
                return _cp(128, stderr="fatal")
            return _cp(0, stdout="")

        with patch.object(quality_gate, "_run", side_effect=_side_effect):
            assert quality_gate._change_set(untracked=True) is None

    def test_fail_closed_when_only_the_index_rung_fails(self) -> None:
        """The index rung must fail closed on its own."""

        def _side_effect(cmd: list[str], *_a, **_k) -> subprocess.CompletedProcess[str]:
            if cmd[:2] == ["git", "merge-base"]:
                return _cp(0, stdout="deadbeef\n")
            if cmd[:2] == ["git", "diff"] and "--cached" in cmd:
                return _cp(128, stderr="fatal")
            return _cp(0, stdout="")

        with patch.object(quality_gate, "_run", side_effect=_side_effect):
            assert quality_gate._change_set(untracked=True) is None

    def test_all_git_output_is_nul_delimited(self) -> None:
        """Every path-listing call must pass `-z`, or
        the C-quoting fail-open returns through whichever one was missed."""
        seen: list[list[str]] = []

        def _side_effect(cmd: list[str], *_a, **_k) -> subprocess.CompletedProcess[str]:
            seen.append(cmd)
            if cmd[:2] == ["git", "merge-base"]:
                return _cp(0, stdout="deadbeef\n")
            return _cp(0, stdout="")

        with patch.object(quality_gate, "_run", side_effect=_side_effect):
            quality_gate._change_set(untracked=True)
        listing = [c for c in seen if c[:2] == ["git", "diff"] or c[:2] == ["git", "ls-files"]]
        assert len(listing) == 4, listing
        for cmd in listing:
            assert "-z" in cmd, f"path-listing call without -z: {cmd!r}"

    # --- QS-371 (D3b): renames list BOTH sides ---

    def test_all_diff_rungs_disable_rename_detection(self) -> None:
        """Every `git diff` rung passes `--no-renames` right after `-z`, or a
        `git mv` out of the package hides the source path from the union (and
        from the cheap-check trigger that consumes it)."""
        seen: list[list[str]] = []

        def _side_effect(cmd: list[str], *_a, **_k) -> subprocess.CompletedProcess[str]:
            seen.append(cmd)
            if cmd[:2] == ["git", "merge-base"]:
                return _cp(0, stdout="deadbeef\n")
            return _cp(0, stdout="")

        with patch.object(quality_gate, "_run", side_effect=_side_effect):
            quality_gate._change_set(untracked=True)
        diffs = [c for c in seen if c[:2] == ["git", "diff"]]
        assert len(diffs) == 3, diffs
        for cmd in diffs:
            assert cmd[:5] == ["git", "diff", "--name-only", "-z", "--no-renames"], cmd

    def test_staged_rename_lists_the_source_path(self, repo: Path) -> None:
        (repo / "moved").mkdir()
        self._git(repo, "mv", "mod.py", "moved/mod.py")
        # Premise: rename-detecting git lists only the destination. Force
        # `diff.renames=true` so the premise holds under a global
        # `diff.renames=false` (QS-371 S4).
        assert (
            "mod.py"
            not in self._git(repo, "-c", "diff.renames=true", "diff", "--name-only", "--cached", "main").splitlines()
        )
        assert "mod.py" not in self._git(repo, "-c", "diff.renames=true", "diff", "--name-only", "main").splitlines()
        paths = self._paths(repo)
        assert paths is not None
        assert "mod.py" in paths, paths
        assert "moved/mod.py" in paths, paths

    def test_committed_rename_lists_the_source_path(self, repo: Path) -> None:
        (repo / "moved").mkdir()
        self._git(repo, "mv", "mod.py", "moved/mod.py")
        self._git(repo, "commit", "-qm", "move")
        # Premise: rename-detecting git lists only the destination. Force
        # `diff.renames=true` so the premise holds under a global
        # `diff.renames=false` (QS-371 S4).
        assert (
            "mod.py"
            not in self._git(repo, "-c", "diff.renames=true", "diff", "--name-only", "main...HEAD").splitlines()
        )
        paths = self._paths(repo)
        assert paths is not None
        assert "mod.py" in paths, paths

    def test_empty_merge_base_stdout_fails_closed(self) -> None:
        """A zero-rc `merge-base` with no sha is unusable — do NOT early-exit."""

        def _side_effect(cmd: list[str], *_a, **_k) -> subprocess.CompletedProcess[str]:
            return _cp(0, stdout="")

        with patch.object(quality_gate, "_run", side_effect=_side_effect):
            assert quality_gate._change_set(untracked=True) is None


class TestImpactedNonPyEarlyExit:
    """QS-290 (S-4, AC1/AC3/AC4): a non-`.py` `--impacted` run does no work.

    testmon fingerprints AST blocks in `.py` files only — verified with a
    positive control: editing `docs/workflow/overview.md`, the very file a
    test module reads and asserts on at runtime, selects ZERO tests. So
    `--impacted` was ALREADY blind here — provided the baseline is WARM.
    Against a cold `.testmondata` testmon select-alls instead, so the exit is
    gated on warmth; see the cold-baseline tests below.
    """

    @pytest.fixture(autouse=True)
    def _warm_baseline(self, tmp_path_factory: pytest.TempPathFactory):
        """Pin a warm baseline: the exit now requires one.

        Without this the "exit fires" tests inherit the ambient `.testmondata` —
        green locally, red on CI, which has no baseline at all. (Same class of
        environment assumption that broke `test_quick_emits_banner` on CI.)
        Tests exercising the COLD path re-patch `TESTMON_DATA` themselves.
        """
        db = tmp_path_factory.mktemp("warm") / ".testmondata"
        _testmon_db(db)
        with patch.object(quality_gate, "TESTMON_DATA", db):
            yield

    def test_returns_0_without_spawning_anything(self, capsys: pytest.CaptureFixture[str]) -> None:
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            _patch_early_exit(["docs/workflow/project-rules.md", "CLAUDE.md"]),
            patch.object(quality_gate, "_resolve_diff_base") as mock_base,
            patch.object(quality_gate, "_stream_pytest") as mock_stream,
            patch.object(quality_gate, "_run") as mock_run,
        ):
            assert quality_gate.check_impacted() == 0
        mock_base.assert_not_called()  # no base resolve → no git fetch
        mock_stream.assert_not_called()  # no pytest
        mock_run.assert_not_called()  # no diff-cover, no git at all
        err = capsys.readouterr().err
        assert "no Python files changed" in err, err

    def test_no_git_fetch_argv_on_the_exit_path(self) -> None:
        """AC3: assert on the argv, not just on `_resolve_diff_base` — the
        fetch must be unreachable however it is spelled."""
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            _patch_early_exit(["docs/a.md"]),
            patch.object(quality_gate, "_run", return_value=_cp(0)) as mock_run,
            patch.object(quality_gate, "_stream_pytest"),
        ):
            assert quality_gate.check_impacted() == 0
        argvs = [c.args[0] for c in mock_run.call_args_list]
        assert not any(a[:2] == ["git", "fetch"] for a in argvs), argvs

    def test_empty_change_set_also_exits(self) -> None:
        """Nothing changed at all → diff-cover has nothing to score → vacuous."""
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            _patch_early_exit([]),
            patch.object(quality_gate, "_resolve_diff_base") as mock_base,
        ):
            assert quality_gate.check_impacted() == 0
        mock_base.assert_not_called()

    def test_unknown_paths_do_not_exit(self) -> None:
        """`None` (a git failure) must fall through to the full pipeline."""
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            _patch_early_exit(None),
            patch.object(quality_gate, "_resolve_diff_base", return_value=None) as mock_base,
        ):
            assert quality_gate.check_impacted() == 0
        mock_base.assert_called_once()  # past the early exit: the diff base was asked for

    @pytest.mark.parametrize("sidecar", ["-wal", "-shm"], ids=["wal", "shm"])
    def test_sidecars_alongside_the_primary_are_not_warm(self, tmp_path: Path, sidecar: str) -> None:
        """`st_size > 0` is only a PROXY for "testmon has a usable baseline",
        and it is unsound while sidecars sit next to the primary.

        Reproduced against real testmon 2.2.0 — a `pytest --testmon` killed
        mid-run leaves:

            .testmondata 4096 B   .testmondata-wal 140112   .testmondata-shm 32768

        `PRAGMA user_version` still reads 14, so `_ensure_testmon_db_safe` does
        NOT purge, and the orphan-sidecar branch only fires when the primary is
        ABSENT — which this is not. So the baseline reads "warm" while testmon
        actually select-alls: a non-`.py` change against that DB ran **40
        passed**, versus `no tests ran` against a cleanly seeded one.

        The same sidecar signature covers an in-flight `--seed-testmon` /
        rebuild, whose window is minutes long on a 7 000-test suite.

        The primary is a testmon-shaped file with product rows (QS-547): warm on
        its own, so the sidecar alone makes it cold.
        """
        db = tmp_path / ".testmondata"
        _testmon_db(db)
        assert quality_gate.__dict__  # sanity: module imported
        with patch.object(quality_gate, "TESTMON_DATA", db):
            assert quality_gate._testmon_baseline_warm() is True  # control
            (tmp_path / f".testmondata{sidecar}").write_bytes(b"x")
            assert quality_gate._testmon_baseline_warm() is False

    def test_sidecar_state_does_not_early_exit(self, tmp_path: Path) -> None:
        """End-to-end: an interrupted/in-flight baseline must fall through to
        the full pass rather than returning a vacuous 0."""
        db = tmp_path / ".testmondata"
        _testmon_db(db)
        (tmp_path / ".testmondata-wal").write_bytes(b"stale frames")
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "TESTMON_DATA", db),
            _patch_early_exit(["docs/a.md"]),
            patch.object(quality_gate, "_resolve_diff_base", return_value=None) as mock_base,
        ):
            assert quality_gate.check_impacted() == 0
        mock_base.assert_called_once()  # past the early exit: the diff base was asked for

    def test_primary_alone_still_early_exits(self, tmp_path: Path) -> None:
        """Negative half: no sidecars → warm → the fast path survives."""
        db = tmp_path / ".testmondata"
        _testmon_db(db)
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "TESTMON_DATA", db),
            _patch_early_exit(["docs/a.md"]),
            patch.object(quality_gate, "_resolve_diff_base") as mock_base,
        ):
            assert quality_gate.check_impacted() == 0
        mock_base.assert_not_called()

    def test_cold_baseline_does_not_early_exit(self, tmp_path: Path) -> None:
        """A COLD `.testmondata` makes the exit a VERDICT change, not a cost shift.

        The exit assumes testmon "could never select a test" for a non-`.py`
        change set. That holds only for a WARM baseline. Proven against real
        testmon:

            COLD (no .testmondata), note.txt changed -> 1 passed     (select-all)
            WARM,                   note.txt changed -> no tests ran (0 selected)

        So a doc-only change that breaks a doc-pinned guard test exited 1 before
        this PR and would return 0 after — a false PASS, the one defect class a
        quality gate must never ship. This PR's OWN guard tests
        (`test_impacted_non_py_honesty.py`, `TestProjectRulesDocGuards`) are
        precisely the tests a cold-baseline doc-only change would stop running.
        """
        absent = tmp_path / ".testmondata"  # never created → cold
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "TESTMON_DATA", absent),
            _patch_early_exit(["docs/a.md"]),
            patch.object(quality_gate, "_resolve_diff_base", return_value=None) as mock_base,
        ):
            assert quality_gate.check_impacted() == 0
        mock_base.assert_called_once()  # past the early exit: the diff base was asked for

    def test_empty_baseline_does_not_early_exit(self, tmp_path: Path) -> None:
        """A present-but-zero-length `.testmondata` is equally cold."""
        empty = tmp_path / ".testmondata"
        empty.write_bytes(b"")
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "TESTMON_DATA", empty),
            _patch_early_exit(["docs/a.md"]),
            patch.object(quality_gate, "_resolve_diff_base", return_value=None) as mock_base,
        ):
            assert quality_gate.check_impacted() == 0
        mock_base.assert_called_once()  # past the early exit: the diff base was asked for

    def test_corrupt_baseline_purged_by_hygiene_does_not_early_exit(self, tmp_path: Path) -> None:
        """The warm probe must be read AFTER hygiene.

        A present, non-empty but CORRUPT `.testmondata` looks warm, yet
        `_ensure_testmon_db_safe` purges it — after which testmon select-alls.
        Gating on the pre-hygiene signal alone would leave exactly the hole
        this fix closes.
        """
        db = tmp_path / ".testmondata"
        db.write_bytes(b"not a sqlite database")
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "COVERAGE_DATA", tmp_path / ".coverage"),
            patch.object(quality_gate, "TESTMON_DATA", db),
            _patch_early_exit(["docs/a.md"]),
            patch.object(quality_gate, "_resolve_diff_base", return_value=None) as mock_base,
        ):
            assert quality_gate.check_impacted() == 0
        mock_base.assert_called_once()  # past the early exit: the diff base was asked for
        assert not db.exists(), "the corrupt baseline must have been purged"

    def test_a_baseline_with_harness_rows_only_does_not_early_exit(self, tmp_path: Path) -> None:
        """QS-547 AC-5 (e): no product rows → no product baseline → the doc-only change takes no early exit."""
        db = _testmon_db(tmp_path / ".testmondata", envs=("harness",))
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "TESTMON_DATA", db),
            _patch_early_exit(["docs/a.md"]),
            patch.object(quality_gate, "_resolve_diff_base", return_value=None) as mock_base,
        ):
            assert quality_gate.check_impacted() == 0
        mock_base.assert_called_once()

    def test_warm_baseline_still_early_exits(self, tmp_path: Path) -> None:
        """The negative half: the fast path must NOT be silently disabled."""
        warm = tmp_path / ".testmondata"
        _testmon_db(warm, envs=("default", "harness"))
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "TESTMON_DATA", warm),
            _patch_early_exit(["docs/a.md"]),
            patch.object(quality_gate, "_resolve_diff_base") as mock_base,
            patch.object(quality_gate, "_stream_pytest") as mock_stream,
        ):
            assert quality_gate.check_impacted() == 0
        mock_base.assert_not_called()
        mock_stream.assert_not_called()

    def test_vanished_baseline_does_not_early_exit(self) -> None:
        """An unreadable / vanished baseline is treated as cold, not warm."""
        fake_db = MagicMock()
        fake_db.stat.side_effect = FileNotFoundError
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "TESTMON_DATA", fake_db),
            _patch_early_exit(["docs/a.md"]),
            patch.object(quality_gate, "_resolve_diff_base", return_value=None) as mock_base,
        ):
            assert quality_gate.check_impacted() == 0
        mock_base.assert_called_once()  # past the early exit: the diff base was asked for

    def test_hygiene_runs_before_the_seam(self, tmp_path: Path) -> None:
        """AC3: `_clean_orphan_cov_shards` must be hoisted ABOVE the seam — the
        exit returns before the old seat would ever have been reached, so
        without the hoist an orphan-shard-leaving crash would never be reaped
        on a non-`.py` run."""
        manager = MagicMock()
        # A real path, not a MagicMock: the warm probe now also checks for
        # `-wal`/`-shm` siblings, and every attribute of a MagicMock is truthy.
        warm = tmp_path / ".testmondata"
        warm.write_bytes(b"\x00" * 4096)
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "TESTMON_DATA", warm),
            patch.object(quality_gate, "_clean_orphan_cov_shards") as mock_clean,
            patch.object(quality_gate, "_ensure_testmon_db_safe") as mock_safe,
            patch.object(quality_gate, "_change_set", return_value=["docs/a.md"]) as mock_seam,
        ):
            manager.attach_mock(mock_clean, "clean")
            manager.attach_mock(mock_safe, "safe")
            manager.attach_mock(mock_seam, "seam")
            assert quality_gate.check_impacted() == 0
        # DB hygiene is hoisted above the seam too: the exit returns before
        # `_run_impacted_pass`, so otherwise a corrupt `.testmondata` is NEVER
        # purged and a developer on a doc-only stretch keeps returning 0 in
        # milliseconds while the DB stays broken.
        assert [c[0] for c in manager.mock_calls] == ["clean", "safe", "seam"], manager.mock_calls

    def test_py_in_change_set_runs_the_pass_with_no_collect_only(self, tmp_path: Path) -> None:
        """AC4: on a change set CONTAINING a `.py` file the exit provably does
        not fire — a testmon pass IS spawned, and no spawned argv contains
        `--collect-only` (the denominator now comes from the run itself)."""
        xml = tmp_path / "coverage.xml"

        class fake(_CountingFakePopen):  # noqa: N801 — a throwaway Popen stand-in
            """Writes coverage.xml on exit, like the real pytest-cov run."""

            calls: list[list[str]] = []
            run_stdout = "..            [ 2/2]\n2 passed in 0.1s\n"

            def wait(self):  # type: ignore[no-untyped-def]
                xml.write_text("<coverage/>")
                return super().wait()

        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            _patch_early_exit(["docs/a.md", "custom_components/quiet_solar/home_model/load.py"]),
            patch.object(quality_gate, "_resolve_diff_base", return_value="origin/main"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "TESTMON_DATA", tmp_path / ".testmondata"),
            patch.object(quality_gate, "_reset_coverage_data"),
            patch.object(quality_gate, "COVERAGE_XML", xml),
            patch.object(quality_gate, "_build_testmon_cmd", return_value=["pytest"]),
            patch.object(quality_gate.subprocess, "Popen", fake),
            patch.object(quality_gate, "_run", return_value=_cp(0, stdout="100%")),
        ):
            assert quality_gate.check_impacted() == 0
        assert len(fake.calls) == 1, f"expected exactly the testmon pass, got {fake.calls!r}"
        assert not any("--collect-only" in c for c in fake.calls), fake.calls


class TestImpactedCheapChecks:
    """QS-371: `--impacted` runs the CI-mirrored cheap checks.

    CI's "Ruff Lint & Format" / mypy / translations steps run on every PR, but
    `--impacted` short-circuited before the full gate's cheap-gate block — a
    green pre-commit gate did not predict a green CI (QS-349 round 9). The
    step now runs on change sets that can move those verdicts. QS-569: a
    failed cheap check (or doc drift) stops the run before any test.
    """

    TOOLS = ["ruff_format", "ruff_lint", "mypy"]
    ALL = ["ruff_format", "ruff_lint", "mypy", "translations"]

    @pytest.fixture(autouse=True)
    def _testmon_db_present(self, tmp_path_factory: pytest.TempPathFactory):
        """Same isolation as `TestCheckImpacted`'s fixture: a present (warm)
        `.testmondata` and a tmp `COVERAGE_DATA`, so no test touches the
        repo's real testmon DB or `.coverage.*` shards."""
        root = tmp_path_factory.mktemp("tmdb")
        db = root / ".testmondata"
        _testmon_db(db)
        with (
            patch.object(quality_gate, "TESTMON_DATA", db),
            patch.object(quality_gate, "COVERAGE_DATA", root / ".coverage"),
        ):
            yield

    @staticmethod
    def _res(name: str, passed: bool = True, detail: str = "", stderr: str = "") -> dict:
        return {"name": name, "passed": passed, "detail": detail, "stderr": stderr}

    @contextlib.contextmanager
    def _checks(self, **results: dict | Exception) -> Iterator[dict[str, MagicMock]]:
        """Patch the four check functions; unspecified ones pass. A value that
        is an Exception is raised by that check (the executor synthesizes)."""
        funcs = {
            "ruff_format": "check_ruff_format",
            "ruff_lint": "check_ruff_lint",
            "mypy": "check_mypy",
            "translations": "check_translations",
        }
        with contextlib.ExitStack() as stack:
            mocks: dict[str, MagicMock] = {}
            for name, attr in funcs.items():
                value = results.get(name, self._res(name))
                if isinstance(value, Exception):
                    mocks[name] = stack.enter_context(patch.object(quality_gate, attr, side_effect=value))
                else:
                    mocks[name] = stack.enter_context(patch.object(quality_gate, attr, return_value=value))
            yield mocks

    @staticmethod
    def _seams(**overrides: Any) -> contextlib.ExitStack:
        """The `check_impacted` seam pattern of `TestCheckImpacted`."""
        stack = contextlib.ExitStack()
        stack.enter_context(patch.object(quality_gate, "_impacted_tooling_available", return_value=True))
        stack.enter_context(patch.object(quality_gate, "_clean_orphan_cov_shards"))
        stack.enter_context(patch.object(quality_gate, "_ensure_testmon_db_safe"))
        for name, value in overrides.items():
            stack.enter_context(patch.object(quality_gate, name, value))
        return stack

    # --- D3: the trigger ---

    @pytest.mark.parametrize(
        ("paths", "expected"),
        [
            (["custom_components/quiet_solar/home_model/load.py"], TOOLS),
            (["pyproject.toml"], TOOLS),
            (["requirements.txt"], TOOLS),
            (["requirements_test.txt"], TOOLS),
            # QS-371 (S2): override-config files + .pyi stubs move the verdict.
            (["mypy.ini"], TOOLS),
            ([".mypy.ini"], TOOLS),
            (["ruff.toml"], TOOLS),
            ([".ruff.toml"], TOOLS),
            (["setup.cfg"], TOOLS),
            (["custom_components/quiet_solar/ruff.toml"], TOOLS),
            # QS-371 (R1): a config ANYWHERE under `custom_components/` (not just
            # the package dir) overrides the root config and flips CI's verdict.
            (["custom_components/ruff.toml"], TOOLS),
            (["custom_components/pyproject.toml"], TOOLS),
            (["custom_components/quiet_solar/foo.pyi"], TOOLS),
            (["custom_components/__init__.py"], TOOLS),
            (["custom_components/__init__.pyi"], TOOLS),
            (["docs/ruff.toml"], []),
            ([".github/workflows/pr-quality.yml"], []),
            (["scripts/qs/quality_gate.py"], TOOLS),
            (["custom_components/quiet_solar/strings.json"], ["translations"]),
            (["custom_components/quiet_solar/translations/en.json"], ["translations"]),
            (["scripts/strings_from_homeassistant.json"], ["translations"]),
            (["scripts/generate_translations.py"], ALL),
            (["scripts/generate-translations.sh"], ["translations"]),
            (["docs/x.md"], []),
            (["scripts/qs/foo.py"], TOOLS),
            (["scripts/foo.py"], TOOLS),
            (["scripts/qs/agent_templates/x.md.j2"], []),
            (["tests/test_x.py"], []),
            # QS-483: the factory's Python files, and what moves their verdict.
            (["tests/qs/test_x.py"], TOOLS),
            (["tests/qs/conftest.py"], TOOLS),
            (["tests/qs/x.pyi"], TOOLS),
            (["tests/test_quality_gate.py"], TOOLS),
            (["scripts/qs/launchers/x.py"], TOOLS),
            (["tests/__init__.py"], TOOLS),
            (["scripts/__init__.py"], TOOLS),
            (["tests/ruff.toml"], TOOLS),
            (["scripts/qs/pyproject.toml"], TOOLS),
            (["tests/qs/.ruff.toml"], TOOLS),
            # QS-483 review F-002: ruff lints notebooks by default.
            (["scripts/nb.ipynb"], TOOLS),
            (["tests/qs/x.ipynb"], TOOLS),
            (["docs/x.ipynb"], []),
            # QS-483 review F-001: a root module can shadow a script module that
            # the scripts import by bare name (`import utils`) for mypy.
            (["utils.py"], TOOLS),
            (["create_pr.pyi"], TOOLS),
            (["utils/x.py"], []),
            (["custom_components/quiet_solar/ui/resources/x.js"], []),
            ([], []),
            (None, ALL),
            (
                ["custom_components/quiet_solar/strings.json", "custom_components/quiet_solar/const.py"],
                ALL,
            ),
        ],
        ids=[
            "package-py",
            "pyproject",
            "requirements",
            "requirements_test",
            "mypy-ini",
            "dot-mypy-ini-root",
            "ruff-toml-root",
            "dot-ruff-toml-root",
            "setup-cfg",
            "package-ruff-toml",
            "components-ruff-toml",
            "components-pyproject",
            "package-pyi",
            "package-parent-init",
            "package-parent-init-pyi",
            "docs-ruff-toml",
            "pr-quality-yml",
            "quality-gate-py",
            "strings-json",
            "translations-dir",
            "ha-strings",
            "generator-py",
            "generator-sh",
            "docs",
            "harness-py",
            "other-scripts-py",
            "harness-non-py",
            "tests",
            "factory-tests-py",
            "factory-conftest",
            "factory-tests-pyi",
            "gate-tests-py",
            "launchers-py",
            "tests-parent-init",
            "scripts-parent-init",
            "tests-ruff-toml",
            "scripts-pyproject",
            "factory-dot-ruff-toml",
            "factory-notebook",
            "factory-tests-notebook",
            "docs-notebook",
            "root-py",
            "root-pyi",
            "root-dir-py",
            "ui-asset",
            "empty",
            "unknown-fails-closed",
            "py-and-strings-ordered",
        ],
    )
    def test_trigger_table(self, paths: list[str] | None, expected: list[str]) -> None:
        """AC6 / AC7 / AC8."""
        assert quality_gate._impacted_cheap_gate_names(paths) == expected

    def test_top_dirs_follow_lint_targets(self) -> None:
        """QS-483 D6: the trigger's top-level directories are derived from
        `LINT_TARGETS`, not hard-coded."""
        assert quality_gate._LINT_TOP_DIRS == ("custom_components/", "scripts/", "tests/")
        assert set(quality_gate._LINT_TOP_DIRS) == {t.split("/", 1)[0] + "/" for t in quality_gate.LINT_TARGETS}

    @pytest.mark.parametrize("shadow", ["models/x.txt", "src/models/x.txt", "pytest/x.txt"])
    def test_disk_layout_does_not_move_ruff_first_party_names(self, tmp_path: Path, shadow: str) -> None:
        """QS-483 review F-006/F-007: ruff's isort sections come from
        pyproject.toml alone, not from which directories exist (ruff's default
        `src` would make any root or `src/` directory a first-party name)."""
        shutil.copy(quality_gate.REPO_ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
        (tmp_path / shadow).parent.mkdir(parents=True)
        (tmp_path / shadow).write_text("")
        probe = tmp_path / "tests" / "qs" / "probe.py"
        probe.parent.mkdir(parents=True)
        # Third-party `models` and `pytest` share a block; `tests` and `utils`
        # are first-party even with no such directory.
        probe.write_text("import os\n\nimport models\nimport pytest\n\nimport tests\nimport utils\n")
        res = subprocess.run(
            [quality_gate.VENV_PYTHON, "-m", "ruff", "check", "--no-cache", "--select", "I", str(probe)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, res.stdout + res.stderr

    # --- D2: the step ---

    @pytest.mark.parametrize("paths", [["docs/x.md", "tests/test_x.py"], []], ids=["doc-only", "empty"])
    def test_no_trigger_skips_without_running_anything(
        self, paths: list[str], capsys: pytest.CaptureFixture[str]
    ) -> None:
        """AC6: never reaches the executor (`max_workers=0` would raise)."""
        with patch.object(quality_gate, "_run_cheap_gates_parallel") as mock_par:
            assert _REAL_IMPACTED_CHEAP_CHECKS(paths) == []
        mock_par.assert_not_called()
        assert "[cheap-checks] SKIP (" in capsys.readouterr().err

    def test_only_selected_gates_run(self, capsys: pytest.CaptureFixture[str]) -> None:
        with self._checks() as mocks:
            assert _REAL_IMPACTED_CHEAP_CHECKS(["pyproject.toml"]) == []
        mocks["ruff_format"].assert_called_once_with()
        mocks["ruff_lint"].assert_called_once_with()
        mocks["mypy"].assert_called_once_with()
        mocks["translations"].assert_not_called()
        assert "[cheap-checks] PASS" in capsys.readouterr().err

    def test_translations_only_change_set(self) -> None:
        with self._checks() as mocks:
            assert _REAL_IMPACTED_CHEAP_CHECKS(["custom_components/quiet_solar/strings.json"]) == []
        mocks["translations"].assert_called_once_with()
        for name in self.TOOLS:
            mocks[name].assert_not_called()

    def test_failure_detail_and_stderr_each_line_prefixed_with_hint(self, capsys: pytest.CaptureFixture[str]) -> None:
        """AC1 / AC10: multi-line tool output is split so every line carries
        the gate prefix; the reproduce/fix command follows."""
        bad = self._res("ruff_format", False, detail="Would reformat: a.py\nWould reformat: b.py", stderr="warn: x")
        with self._checks(ruff_format=bad):
            assert _REAL_IMPACTED_CHEAP_CHECKS(["pyproject.toml"]) == ["ruff_format"]
        err = capsys.readouterr().err
        assert "[ruff_format] Would reformat: a.py" in err
        assert "[ruff_format] Would reformat: b.py" in err
        assert "[ruff_format] warn: x" in err
        assert (
            "[ruff_format] fix: venv/bin/ruff format custom_components/quiet_solar/ scripts/ tests/qs/ tests/test_quality_gate.py\n"
            in err
        )
        assert "[cheap-checks] FAIL (ruff_format)" in err

    def test_stderr_only_failure_is_shown(self, capsys: pytest.CaptureFixture[str]) -> None:
        """AC10: a tool that fails with stdout empty (broken config, rc 127)
        still prints a reason."""
        bad = self._res("mypy", False, detail="", stderr="pyproject.toml: invalid")
        with self._checks(mypy=bad):
            assert _REAL_IMPACTED_CHEAP_CHECKS(["pyproject.toml"]) == ["mypy"]
        err = capsys.readouterr().err
        assert "[mypy] pyproject.toml: invalid" in err
        assert (
            "[mypy] rerun: venv/bin/python -m mypy custom_components/quiet_solar/ scripts/ tests/qs/ tests/test_quality_gate.py\n"
            in err
        )

    def test_synthesized_exception_prints_its_stderr(self, capsys: pytest.CaptureFixture[str]) -> None:
        with self._checks(ruff_lint=RuntimeError("boom")):
            assert _REAL_IMPACTED_CHEAP_CHECKS(["pyproject.toml"]) == ["ruff_lint"]
        err = capsys.readouterr().err
        assert "[ruff_lint] <exception>: boom" in err
        assert (
            "[ruff_lint] rerun: venv/bin/ruff check custom_components/quiet_solar/ scripts/ tests/qs/ tests/test_quality_gate.py (add --fix to auto-fix)\n"
            in err
        )

    def test_translations_failure_prints_detail_and_no_hint(self, capsys: pytest.CaptureFixture[str]) -> None:
        bad = {"name": "translations", "passed": False, "detail": "en.json was outdated"}
        with self._checks(translations=bad):
            assert _REAL_IMPACTED_CHEAP_CHECKS(["custom_components/quiet_solar/strings.json"]) == ["translations"]
        err_lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.startswith("[translations]")]
        assert err_lines == ["[translations] en.json was outdated"], err_lines

    def test_failures_are_ordered_whatever_the_completion_order(self, capsys: pytest.CaptureFixture[str]) -> None:
        """AC2: `_run_cheap_gates_parallel` returns in completion order."""
        unordered = [
            self._res("translations", False, detail="t"),
            self._res("mypy", False, detail="m"),
            self._res("ruff_lint"),
            self._res("ruff_format", False, detail="f"),
        ]
        with patch.object(quality_gate, "_run_cheap_gates_parallel", return_value=unordered):
            assert _REAL_IMPACTED_CHEAP_CHECKS(None) == ["ruff_format", "mypy", "translations"]
        assert "[cheap-checks] FAIL (ruff_format, mypy, translations)" in capsys.readouterr().err

    # --- D1b: failure dicts carry stderr; generator failure FAILs ---

    @pytest.mark.parametrize(
        ("fn", "name"),
        [
            ("check_ruff_format", "ruff_format"),
            ("check_ruff_lint", "ruff_lint"),
            ("check_mypy", "mypy"),
        ],
        ids=["ruff_format", "ruff_lint", "mypy"],
    )
    @pytest.mark.parametrize("rc", [2, 0], ids=["fail", "pass"])
    def test_tool_check_carries_stderr(self, fn: str, name: str, rc: int) -> None:
        """AC10: stderr in the failure dict; both empty on a pass."""
        with patch.object(quality_gate, "_run", return_value=_cp(rc, stdout="", stderr="  config broken  ")):
            result = getattr(quality_gate, fn)()
        assert result["name"] == name
        assert result["passed"] is (rc == 0)
        assert result["detail"] == ""
        assert result["stderr"] == ("config broken" if rc else "")

    def test_translations_generator_failure_fails(self, tmp_path: Path) -> None:
        """AC11: the generator exits 1 before writing, so `en.json` is
        unchanged — CI fails on the exit code, and so must the local check."""
        strings = tmp_path / "strings.json"
        strings.write_text("{}")
        en = tmp_path / "en.json"
        en.write_text("{}")
        with (
            patch.object(quality_gate, "STRINGS_JSON", strings),
            patch.object(quality_gate, "TRANSLATIONS_EN", en),
            patch.object(quality_gate, "_run", return_value=_cp(1, stderr="ERROR: missing reference [%key:x%]\n")),
        ):
            result = quality_gate.check_translations()
        assert result["name"] == "translations"
        assert result["passed"] is False
        # QS-371 (S3): the headline reports the exit code, not a specific cause.
        assert "generate-translations.sh exited 1" in result["detail"]
        assert result["stderr"] == "ERROR: missing reference [%key:x%]"

    def test_translations_generator_success_unchanged_passes(self, tmp_path: Path) -> None:
        strings = tmp_path / "strings.json"
        strings.write_text("{}")
        en = tmp_path / "en.json"
        en.write_text("{}")
        with (
            patch.object(quality_gate, "STRINGS_JSON", strings),
            patch.object(quality_gate, "TRANSLATIONS_EN", en),
            patch.object(quality_gate, "_run", return_value=_cp(0)),
        ):
            assert quality_gate.check_translations()["passed"] is True

    def test_missing_strings_json_fails(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        """QS-371 (S1): a deleted strings.json triggers the gate, and CI's
        generator step fails on it, so the local check must FAIL, not SKIP."""
        with patch.object(quality_gate, "STRINGS_JSON", tmp_path / "absent.json"):
            result = quality_gate.check_translations()
        assert result["name"] == "translations"
        assert result["passed"] is False
        assert "custom_components/quiet_solar/strings.json is missing" in result["detail"]
        # QS-371 (R3): pin the emitted status line (via `_emit`, to stderr).
        assert "[translations] FAIL (no strings.json)" in capsys.readouterr().err

    def test_missing_generate_script_fails(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        """QS-371 (S1): a deleted generate-translations.sh triggers the gate,
        and CI's generator step fails on it, so the local check must FAIL."""
        strings = tmp_path / "strings.json"
        strings.write_text("{}")
        with (
            patch.object(quality_gate, "STRINGS_JSON", strings),
            patch.object(quality_gate, "REPO_ROOT", tmp_path),
        ):
            result = quality_gate.check_translations()
        assert result["name"] == "translations"
        assert result["passed"] is False
        assert "scripts/generate-translations.sh is missing" in result["detail"]
        # QS-371 (R3): pin the emitted status line (via `_emit`, to stderr).
        assert "[translations] FAIL (no generate script)" in capsys.readouterr().err

    # --- D4: wiring into check_impacted ---

    _STOP_PATHS = [
        "custom_components/quiet_solar/const.py",
        "custom_components/quiet_solar/strings.json",
        "scripts/qs/utils.py",
    ]

    @pytest.mark.parametrize(
        ("failing", "expected", "hints"),
        [
            (["ruff_format"], "ruff_format", ["fix: venv/bin/ruff format"]),
            (["ruff_lint"], "ruff_lint", ["rerun: venv/bin/ruff check"]),
            (["mypy"], "mypy", ["rerun: venv/bin/python -m mypy"]),
            (["translations"], "translations", []),
            (["doc_drift"], "doc_drift", []),
            (["mypy", "ruff_format"], "ruff_format, mypy", ["fix: venv/bin/ruff format", "-m mypy"]),
            (["doc_drift", "translations"], "translations, doc_drift", []),
        ],
        ids=["format", "lint", "mypy", "translations", "doc-drift", "two-ordered", "cheap-and-drift"],
    )
    def test_a_cheap_failure_stops_before_any_test(
        self,
        failing: list[str],
        expected: str,
        hints: list[str],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """QS-569 AC-1: exit 1, no extra test, no tail, no harness run (nor its selection, review
        F-002); doc drift runs even when a cheap check failed; the verdict is the LAST line of the output."""
        bad = {
            name: self._res(name, False, detail=f"{name} line 1\n{name} line 2")
            for name in failing
            if name != "doc_drift"
        }
        drift = MagicMock(return_value=["doc_drift"] if "doc_drift" in failing else [])
        never = MagicMock(side_effect=AssertionError("no test may run after a failed cheap check"))
        with (
            self._seams(
                _impacted_cheap_checks=_REAL_IMPACTED_CHEAP_CHECKS,
                _impacted_doc_drift=drift,
                _impacted_extra_tests=never,
                _check_impacted_tail=never,
                _impacted_harness=never,
                _harness_selection=never,
                _change_set=MagicMock(return_value=self._STOP_PATHS),
            ),
            self._checks(**bad),
        ):
            assert quality_gate.check_impacted() == 1
        drift.assert_called_once_with(self._STOP_PATHS)
        never.assert_not_called()
        err = capsys.readouterr().err
        for name in bad:
            assert f"[{name}] {name} line 1" in err
            assert f"[{name}] {name} line 2" in err
        for hint in hints:
            assert hint in err
        assert err.splitlines()[-1] == f"[impacted] FAIL (checks failed: {expected}; tests not run)"

    def test_step_receives_the_early_exit_paths(self) -> None:
        tail = MagicMock(return_value=0)
        with self._seams(
            _change_set=MagicMock(return_value=["pyproject.toml"]),
            _check_impacted_tail=tail,
        ):
            assert quality_gate.check_impacted() == 0
        quality_gate._impacted_cheap_checks.assert_called_once_with(["pyproject.toml"])
        tail.assert_called_once_with(early_exit_paths=["pyproject.toml"], was_incremental=True)

    def test_lane_failure_short_circuits_before_the_cheap_checks(self) -> None:
        with self._seams(
            _check_lane_targets=MagicMock(return_value=quality_gate.LaneCheckResult(declaration_missing="x")),
            _change_set=MagicMock(return_value=_DEFAULT_EARLY_EXIT_PATHS),
        ):
            assert quality_gate.check_impacted() == 1
        quality_gate._impacted_cheap_checks.assert_not_called()

    @pytest.mark.parametrize("tail_rc", [0, 1, 4])
    @pytest.mark.parametrize("extra", [["extra_tests"], []], ids=["extra-fail", "extra-pass"])
    def test_verdict_matrix(self, tail_rc: int, extra: list[str], capsys: pytest.CaptureFixture[str]) -> None:
        """AC4, QS-569 AC-2: an extra-tests failure turns a 0 into 1, never masks a non-zero code."""
        with self._seams(
            _impacted_extra_tests=MagicMock(return_value=extra),
            _change_set=MagicMock(return_value=_DEFAULT_EARLY_EXIT_PATHS),
            _check_impacted_tail=MagicMock(return_value=tail_rc),
        ):
            rc = quality_gate.check_impacted()
        err = capsys.readouterr().err
        if not extra:
            assert rc == tail_rc
            assert "[impacted] FAIL (checks" not in err
            assert "note: checks also failed" not in err
        elif tail_rc == 0:
            assert rc == 1
            assert err.splitlines()[-1] == "[impacted] FAIL (checks failed: extra_tests)"
        else:
            assert rc == tail_rc
            assert err.splitlines()[-1] == "[impacted] note: checks also failed: extra_tests"

    def _through_real_tail(self, **overrides: Any) -> int:
        with self._seams(_impacted_extra_tests=MagicMock(return_value=["extra_tests"]), **overrides):
            return quality_gate.check_impacted()

    def test_real_tail_early_exit_becomes_1(self, capsys: pytest.CaptureFixture[str]) -> None:
        """AC4 end-to-end: the non-`.py` early exit prints its PASS lines, yet
        the run exits 1 and ends on the extra tests' verdict."""
        rc = self._through_real_tail(
            _change_set=MagicMock(return_value=["pyproject.toml"]),
            _resolve_diff_base=MagicMock(side_effect=AssertionError("early exit expected")),
        )
        assert rc == 1
        err = capsys.readouterr().err
        assert "no Python files changed" in err
        assert err.splitlines()[-1] == "[impacted] FAIL (checks failed: extra_tests)"

    def test_real_tail_no_base_becomes_1(self) -> None:
        rc = self._through_real_tail(
            _change_set=MagicMock(return_value=_DEFAULT_EARLY_EXIT_PATHS),
            _resolve_diff_base=MagicMock(return_value=None),
        )
        assert rc == 1

    def test_real_tail_pass_becomes_1(self) -> None:
        run_pass = MagicMock(return_value=(quality_gate._IMPACTED_PASS, False))
        rc = self._through_real_tail(
            _change_set=MagicMock(return_value=_DEFAULT_EARLY_EXIT_PATHS),
            _resolve_diff_base=MagicMock(return_value="origin/main"),
            _run_impacted_pass=run_pass,
        )
        assert rc == 1
        run_pass.assert_called_once_with("origin/main")

    def test_real_tail_self_heal_retry_pass_becomes_1(self) -> None:
        run_pass = MagicMock(
            side_effect=[
                (quality_gate._IMPACTED_CHANGED_LINES_UNCOVERED, False),
                (quality_gate._IMPACTED_PASS, True),
            ]
        )
        rebuild = MagicMock()
        rc = self._through_real_tail(
            _change_set=MagicMock(return_value=_DEFAULT_EARLY_EXIT_PATHS),
            _resolve_diff_base=MagicMock(return_value="origin/main"),
            _run_impacted_pass=run_pass,
            _rebuild_testmon_baseline=rebuild,
        )
        assert rc == 1
        assert run_pass.call_count == 2
        rebuild.assert_called_once_with()

    @pytest.mark.parametrize("mypy_passes", [False, True], ids=["mypy-fails", "all-pass"])
    def test_config_only_change_set_is_checked(self, mypy_passes: bool, capsys: pytest.CaptureFixture[str]) -> None:
        """AC5: `pyproject.toml` only, warm baseline — the tool gates run
        BEFORE the non-`.py` early exit, and a failure stops the run before it (QS-569 AC-1)."""
        mypy = self._res("mypy", mypy_passes, detail="" if mypy_passes else "error: x")
        with (
            self._seams(
                _impacted_cheap_checks=_REAL_IMPACTED_CHEAP_CHECKS,
                _change_set=MagicMock(return_value=["pyproject.toml"]),
                _testmon_baseline_warm=MagicMock(return_value=True),
                _resolve_diff_base=MagicMock(side_effect=AssertionError("early exit expected")),
            ),
            self._checks(mypy=mypy) as mocks,
        ):
            rc = quality_gate.check_impacted()
        for name in self.TOOLS:
            mocks[name].assert_called_once()
        mocks["translations"].assert_not_called()
        err = capsys.readouterr().err
        if mypy_passes:
            assert rc == 0
            assert "[cheap-checks] PASS" in err
            assert "no Python files changed" in err
        else:
            assert rc == 1
            assert "no Python files changed" not in err
            assert err.splitlines()[-1] == "[impacted] FAIL (checks failed: mypy; tests not run)"


class TestTestmonSchemaVersion:
    """QS-278 #01-1: `_testmon_schema_version` probes VENV_PYTHON for testmon's DATA_VERSION."""

    def test_parses_int_from_probe_stdout(self) -> None:
        with patch.object(quality_gate, "_run", return_value=_cp(0, stdout="14\n")) as mock_run:
            assert quality_gate._testmon_schema_version() == 14
        assert mock_run.call_args.args[0][0] == quality_gate.VENV_PYTHON

    def test_returns_none_when_probe_fails(self) -> None:
        with patch.object(quality_gate, "_run", return_value=_cp(1, stderr="ModuleNotFoundError")):
            assert quality_gate._testmon_schema_version() is None

    def test_returns_none_on_unparseable_stdout(self) -> None:
        with patch.object(quality_gate, "_run", return_value=_cp(0, stdout="not-an-int")):
            assert quality_gate._testmon_schema_version() is None


class TestResetCoverageData:
    """QS-278: `_reset_coverage_data` clears the persistent coverage data."""

    def test_removes_primary_data_and_xdist_shards(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        # #01-5: shards are globbed from COVERAGE_DATA's own dir — patching it
        # alone must clear both the primary file and the shards.
        data = tmp_path / ".coverage"
        data.write_text("primary")
        shard = tmp_path / ".coverage.host.12345"
        shard.write_text("shard")
        monkeypatch.setattr(quality_gate, "COVERAGE_DATA", data)

        quality_gate._reset_coverage_data()

        assert not data.exists()
        assert not shard.exists()

    def test_is_noop_when_no_data_present(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Absent data must not raise (first-ever run)."""
        monkeypatch.setattr(quality_gate, "COVERAGE_DATA", tmp_path / ".coverage")
        quality_gate._reset_coverage_data()  # must not raise


class TestCleanOrphanCovShards:
    """QS-283 A1 (AC#1): `_clean_orphan_cov_shards` reaps only `.coverage.*`
    shards; the combined `.coverage` survives."""

    def test_removes_shard_but_keeps_combined_coverage(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        combined = tmp_path / ".coverage"
        combined.write_text("combined")
        shard = tmp_path / ".coverage.host.4242.XYZ"
        shard.write_text("orphan shard")
        monkeypatch.setattr(quality_gate, "COVERAGE_DATA", combined)

        quality_gate._clean_orphan_cov_shards()

        assert combined.exists(), "the combined .coverage must survive (warm baseline)"
        assert not shard.exists(), "a pre-existing orphan shard must be removed"

    def test_is_noop_when_no_shards_present(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        combined = tmp_path / ".coverage"
        combined.write_text("combined")
        monkeypatch.setattr(quality_gate, "COVERAGE_DATA", combined)
        quality_gate._clean_orphan_cov_shards()  # must not raise
        assert combined.exists()

    def test_uses_same_glob_as_reset_coverage_data(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The two helpers must share the shard-matching rule (they differ
        ONLY in whether the primary `.coverage` is also unlinked)."""
        combined = tmp_path / ".coverage"
        combined.write_text("combined")
        for name in (".coverage.a.1", ".coverage.b.2"):
            (tmp_path / name).write_text("shard")
        monkeypatch.setattr(quality_gate, "COVERAGE_DATA", combined)

        quality_gate._clean_orphan_cov_shards()
        remaining = sorted(p.name for p in tmp_path.glob(".coverage*"))
        assert remaining == [".coverage"], remaining


class TestRebuildTestmonBaseline:
    """QS-283: `_rebuild_testmon_baseline` purges the DB AND clears coverage."""

    def test_purges_db_and_resets_coverage(self) -> None:
        with (
            patch.object(quality_gate, "_purge_testmon_db") as mock_purge,
            patch.object(quality_gate, "_reset_coverage_data") as mock_reset,
        ):
            quality_gate._rebuild_testmon_baseline()
        mock_purge.assert_called_once()
        mock_reset.assert_called_once()


class TestCheckImpactedSelfHeal:
    """QS-283 A4 (AC#4, AC#7): the self-heal retry on an incremental
    changed-line FAIL.

    The seam: patch `_run_impacted_pass` with a list of verdicts (its two
    return values drive the retry branch), patch `_rebuild_testmon_baseline`
    (so the retry touches no disk), patch `_clean_orphan_cov_shards` (so the
    real `.coverage` dir is never globbed), and control `was_incremental` by
    seeding / clearing `.testmondata` under `tmp_path`.
    """

    CHANGED = quality_gate._IMPACTED_CHANGED_LINES_UNCOVERED
    PASS = quality_gate._IMPACTED_PASS
    TESTS_FAILED = quality_gate._IMPACTED_TESTS_FAILED

    def _run(
        self,
        *,
        db: Path,
        verdicts: list[str],
        select_all: list[bool] | None = None,
    ):
        """Drive `check_impacted` with a mocked `_run_impacted_pass`.

        `_run_impacted_pass` returns `(verdict, ran_select_all)`; `select_all`
        supplies the per-call `ran_select_all` flag (defaults to all False —
        an incremental selection)."""
        flags = select_all if select_all is not None else [False] * len(verdicts)
        mock_pass = MagicMock(side_effect=list(zip(verdicts, flags)))
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            _patch_early_exit(),
            patch.object(quality_gate, "_resolve_diff_base", return_value="origin/main"),
            patch.object(quality_gate, "TESTMON_DATA", db),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "_rebuild_testmon_baseline") as mock_rebuild,
            patch.object(quality_gate, "_run_impacted_pass", mock_pass),
        ):
            rc = quality_gate.check_impacted()
        return rc, mock_rebuild, mock_pass

    @staticmethod
    def _incremental_db(tmp_path: Path) -> Path:
        db = tmp_path / ".testmondata"
        _testmon_db(db)  # present + non-empty → was_incremental True
        return db

    def test_incremental_false_fail_recovers_to_pass(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        """An incremental changed-line FAIL that is a desync recovers to PASS
        after exactly one rebuild + retry; the self-heal notice is emitted."""
        rc, mock_rebuild, mock_pass = self._run(db=self._incremental_db(tmp_path), verdicts=[self.CHANGED, self.PASS])
        assert rc == 0
        mock_rebuild.assert_called_once()
        assert mock_pass.call_count == 2, "exactly one rebuild + one retry"
        assert "rebuilding testmon baseline" in capsys.readouterr().err

    def test_incremental_genuine_gap_still_exits_1(self, tmp_path: Path) -> None:
        """A genuine gap fails the retry too → exit 1 (one rebuild, one retry)."""
        rc, mock_rebuild, mock_pass = self._run(
            db=self._incremental_db(tmp_path), verdicts=[self.CHANGED, self.CHANGED]
        )
        assert rc == 1
        mock_rebuild.assert_called_once()
        assert mock_pass.call_count == 2

    def test_select_all_fail_does_not_retry(self, tmp_path: Path) -> None:
        """A select-all run (absent DB → was_incremental False) FAILs as ground
        truth — no wasted rebuild/retry on the normal TDD-red case."""
        absent = tmp_path / ".testmondata"  # never created
        rc, mock_rebuild, mock_pass = self._run(db=absent, verdicts=[self.CHANGED])
        assert rc == 1
        mock_rebuild.assert_not_called()
        assert mock_pass.call_count == 1

    def test_empty_db_is_not_incremental_so_no_retry(self, tmp_path: Path) -> None:
        """A present-but-empty `.testmondata` (size 0) is select-all, not
        incremental — `was_incremental` keys on size>0, so no retry fires."""
        empty = tmp_path / ".testmondata"
        empty.write_bytes(b"")  # present but zero-length
        rc, mock_rebuild, mock_pass = self._run(db=empty, verdicts=[self.CHANGED])
        assert rc == 1
        mock_rebuild.assert_not_called()
        assert mock_pass.call_count == 1

    def test_testmondata_vanishing_before_stat_is_non_incremental(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Review fix #02: if `.testmondata` is unlinked (concurrent run / other
        worktree / mid-purge) so `TESTMON_DATA.stat()` raises `FileNotFoundError`,
        `check_impacted` must NOT crash — it treats the run as non-incremental
        (was_incremental False), so a changed-line FAIL exits 1 with no retry."""
        fake_db = MagicMock()
        fake_db.stat.side_effect = FileNotFoundError  # vanished between probe and read
        mock_pass = MagicMock(side_effect=[(self.CHANGED, False)])
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            _patch_early_exit(),
            patch.object(quality_gate, "_resolve_diff_base", return_value="origin/main"),
            patch.object(quality_gate, "TESTMON_DATA", fake_db),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            # Hygiene is hoisted into `check_impacted`, so it is no longer
            # covered by the `_run_impacted_pass` mock. Left real, it would
            # `sqlite3.connect(str(MagicMock))` and create a file literally
            # named `<MagicMock id=...>` in the repo root.
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "_rebuild_testmon_baseline") as mock_rebuild,
            patch.object(quality_gate, "_run_impacted_pass", mock_pass),
        ):
            assert quality_gate.check_impacted() == 1  # must not raise
        # The warm probe is read TWICE now: once pre-hygiene (the QS-283
        # self-heal signal) and once post-hygiene (the early-exit gate). What
        # matters is that a vanishing baseline raises through neither.
        assert fake_db.stat.call_count >= 1
        mock_rebuild.assert_not_called()  # non-incremental → no self-heal retry
        assert mock_pass.call_count == 1
        assert "rebuilding testmon baseline" not in capsys.readouterr().err

    def test_first_pass_success_never_rebuilds_or_emits_notice(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A never-failed PASS is distinguishable from a recovered PASS: no
        rebuild, no self-heal notice."""
        rc, mock_rebuild, mock_pass = self._run(db=self._incremental_db(tmp_path), verdicts=[self.PASS])
        assert rc == 0
        mock_rebuild.assert_not_called()
        assert mock_pass.call_count == 1
        assert "rebuilding testmon baseline" not in capsys.readouterr().err

    def test_non_retriable_verdict_exits_1_without_retry(self, tmp_path: Path) -> None:
        """A non-changed-line failure (e.g. selected tests failed) is genuine
        even on an incremental run — it must not trigger the self-heal."""
        rc, mock_rebuild, mock_pass = self._run(db=self._incremental_db(tmp_path), verdicts=[self.TESTS_FAILED])
        assert rc == 1
        mock_rebuild.assert_not_called()
        assert mock_pass.call_count == 1

    def test_first_pass_select_alled_suppresses_retry(self, tmp_path: Path) -> None:
        """Review fix #01: even with a warm pre-hygiene baseline
        (`was_incremental` True), if the FIRST pass itself select-all'd
        (`ran_select_all` True — hygiene purged a corrupt/schema-mismatched DB
        mid-pass) the changed-line FAIL is ground truth, so no retry fires."""
        rc, mock_rebuild, mock_pass = self._run(
            db=self._incremental_db(tmp_path), verdicts=[self.CHANGED], select_all=[True]
        )
        assert rc == 1
        mock_rebuild.assert_not_called()
        assert mock_pass.call_count == 1

    def test_corrupt_baseline_purged_midpass_does_not_self_heal(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Review fix #01 (real path, no mock of `_run_impacted_pass`): a
        present+non-empty but CORRUPT `.testmondata` makes `was_incremental`
        True, yet `_ensure_testmon_db_safe` purges it inside the first pass so
        that pass select-alls. A genuine changed-line gap must run EXACTLY one
        pass, emit NO self-heal notice, and exit 1 — not waste a second
        full-suite select-all."""
        db = tmp_path / ".testmondata"
        db.write_bytes(b"not a sqlite database")  # warm pre-hygiene, purged as corrupt
        xml = tmp_path / "coverage.xml"

        def _emit_xml(*_a: object, **_k: object) -> dict:
            xml.write_text("<coverage/>")
            return {"name": "pytest", "passed": True}

        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            _patch_early_exit(),
            patch.object(quality_gate, "_resolve_diff_base", return_value="origin/main"),
            patch.object(quality_gate, "TESTMON_DATA", db),
            patch.object(quality_gate, "COVERAGE_DATA", tmp_path / ".coverage"),
            patch.object(quality_gate, "COVERAGE_XML", xml),
            # _ensure_testmon_db_safe runs for REAL → detects corruption → purges
            # db → the pass select-alls (ran_select_all True).
            patch.object(quality_gate, "_build_testmon_cmd", return_value=["pytest"]),
            patch.object(quality_gate, "_stream_pytest", side_effect=_emit_xml) as mock_stream,
            patch.object(quality_gate, "_run", return_value=_cp(1, stdout="Coverage: 50%", stderr="gap")),
            patch.object(quality_gate, "_rebuild_testmon_baseline") as mock_rebuild,
        ):
            assert quality_gate.check_impacted() == 1
        assert not db.exists(), "the corrupt baseline must have been purged by hygiene"
        mock_rebuild.assert_not_called()
        assert mock_stream.call_count == 1, "exactly one pass — no wasted self-heal retry"
        assert "rebuilding testmon baseline" not in capsys.readouterr().err

    def test_retry_non_coverage_failure_surfaces_its_diagnostic(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Review fix #03 (real `_run_impacted_pass`): a self-heal retry whose
        SECOND pass fails for a non-coverage reason (selected tests failed)
        exits 1 AND still surfaces that pass's per-verdict diagnostic on stderr
        — the collapse to exit 1 does not swallow the message (the fix-#01
        claim, now under test).

        First pass: warm incremental baseline → changed-line miss (triggers
        self-heal). Second pass (post-rebuild): selected tests fail."""
        db = tmp_path / ".testmondata"
        _testmon_db(db)  # present + non-empty → was_incremental True
        xml = tmp_path / "coverage.xml"

        def _stream(*_a: object, **_k: object) -> dict:
            # Call 1 (first pass): write coverage.xml and pass so diff-cover runs.
            # Call 2 (retry pass): selected tests fail → _IMPACTED_TESTS_FAILED.
            if _stream.calls == 0:
                xml.write_text("<coverage/>")
                _stream.calls += 1
                return {"name": "pytest", "passed": True}
            _stream.calls += 1
            return {"name": "pytest", "passed": False}

        _stream.calls = 0  # type: ignore[attr-defined]

        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            _patch_early_exit(),
            patch.object(quality_gate, "_resolve_diff_base", return_value="origin/main"),
            patch.object(quality_gate, "TESTMON_DATA", db),
            patch.object(quality_gate, "COVERAGE_DATA", tmp_path / ".coverage"),
            patch.object(quality_gate, "COVERAGE_XML", xml),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            # No-op hygiene so the warm DB stays present → both passes incremental.
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "_build_testmon_cmd", return_value=["pytest"]),
            patch.object(quality_gate, "_stream_pytest", side_effect=_stream),
            # First pass diff-cover → non-zero (changed lines uncovered).
            patch.object(quality_gate, "_run", return_value=_cp(1, stdout="Coverage: 50%", stderr="gap")),
            # Rebuild is a no-op (keeps db present) so the retry runs the real pass.
            patch.object(quality_gate, "_rebuild_testmon_baseline") as mock_rebuild,
        ):
            assert quality_gate.check_impacted() == 1
        mock_rebuild.assert_called_once()  # self-heal fired
        err = capsys.readouterr().err
        assert "rebuilding testmon baseline" in err
        # The retry's own per-verdict diagnostic must still surface.
        assert "FAIL (selected tests failed)" in err


class TestSelfHealJournal:
    """Each self-heal leaves one line in the gate's journal: how long the second pass took, what it found."""

    CHANGED = quality_gate._IMPACTED_CHANGED_LINES_UNCOVERED
    PASS = quality_gate._IMPACTED_PASS

    def _impacted(self, tmp_path: Path, verdicts: list[str], *, warm: bool = True) -> tuple[int, list[dict]]:
        db = tmp_path / ".testmondata"
        if warm:
            _testmon_db(db)
        journal = tmp_path / "git" / "qs-gate-journal.jsonl"
        journal.parent.mkdir()
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            _patch_early_exit(),
            patch.object(quality_gate, "_resolve_diff_base", return_value="origin/main"),
            patch.object(quality_gate, "TESTMON_DATA", db),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "_rebuild_testmon_baseline"),
            patch.object(quality_gate, "_run_impacted_pass", side_effect=[(v, False) for v in verdicts]),
            patch.object(quality_gate, "_gate_journal", return_value=journal),
        ):
            rc = quality_gate.check_impacted()
        lines = journal.read_text().splitlines() if journal.exists() else []
        return rc, [json.loads(line) for line in lines]

    @pytest.mark.parametrize(("second", "rc"), [(PASS, 0), (CHANGED, 1)], ids=["healed", "real-gap"])
    def test_a_self_heal_is_journaled_with_its_verdict(self, tmp_path: Path, second: str, rc: int) -> None:
        got, entries = self._impacted(tmp_path, [self.CHANGED, second])
        assert got == rc
        assert len(entries) == 1
        entry = entries[0]
        assert entry["event"] == "self-heal" and entry["verdict"] == second
        assert isinstance(entry["seconds"], float) and entry["seconds"] >= 0
        assert isinstance(entry["branch"], str)
        assert datetime.fromisoformat(entry["date"]).tzinfo is not None

    def test_entries_accumulate(self, tmp_path: Path) -> None:
        self._impacted(tmp_path, [self.CHANGED, self.PASS])
        journal = tmp_path / "git" / "qs-gate-journal.jsonl"
        with patch.object(quality_gate, "_gate_journal", return_value=journal):
            quality_gate._journal_self_heal(12.34, self.CHANGED)
        entries = [json.loads(line) for line in journal.read_text().splitlines()]
        assert [e["verdict"] for e in entries] == [self.PASS, self.CHANGED]
        assert entries[1]["seconds"] == 12.3

    @pytest.mark.parametrize(
        ("verdicts", "warm"),
        [([PASS], True), ([CHANGED], False), ([quality_gate._IMPACTED_TESTS_FAILED], True)],
        ids=["first-pass-green", "cold-baseline", "tests-failed"],
    )
    def test_no_self_heal_no_entry(self, tmp_path: Path, verdicts: list[str], warm: bool) -> None:
        _rc, entries = self._impacted(tmp_path, verdicts, warm=warm)
        assert entries == []

    def test_an_unwritable_journal_never_fails_the_gate(self, tmp_path: Path) -> None:
        with patch.object(quality_gate, "_gate_journal", return_value=tmp_path / "no-such-dir" / "j.jsonl"):
            quality_gate._journal_self_heal(1.0, self.PASS)
        with patch.object(quality_gate, "_gate_journal", return_value=None):
            quality_gate._journal_self_heal(1.0, self.PASS)

    def test_the_journal_lives_under_the_common_git_directory(self) -> None:
        """Shared by every worktree, and it outlives them."""
        common = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=str(quality_gate.REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        assert _REAL_GATE_JOURNAL() == Path(common).resolve() / "qs-gate-journal.jsonl"

    def test_no_journal_when_git_cannot_name_the_directory(self) -> None:
        with patch.object(quality_gate, "_run", return_value=_cp(128, stderr="not a git repository")):
            assert _REAL_GATE_JOURNAL() is None


class TestTestmonAvailable:
    """review-fix S2: `_testmon_available` probes ONLY testmon, never diff-cover."""

    @pytest.mark.parametrize(
        ("probe_rc", "expected"),
        [(0, True), (1, False)],
        ids=["importable", "missing"],
    )
    def test_probe_result_maps_to_bool(self, probe_rc: int, expected: bool) -> None:
        with patch.object(quality_gate, "_run", return_value=_cp(probe_rc)) as mock_run:
            assert quality_gate._testmon_available() is expected
        cmd = mock_run.call_args.args[0]
        assert cmd[0] == quality_gate.VENV_PYTHON
        assert "testmon" in cmd[-1]
        assert "diff_cover" not in cmd[-1]  # narrower than _impacted_tooling_available


def _testmon_db(
    path: Path, *, tests: int = 3, version: int = 14, note: str = "", envs: tuple[str, ...] = ("default",)
) -> Path:
    """A small SQLite file shaped like a testmon baseline (QS-547: `environment`, and `test_execution` rows
    with an `environment_id`): `tests` rows in each of `envs`; `note` tells two of them apart."""
    conn = sqlite3.connect(str(path))
    conn.execute(
        "CREATE TABLE environment (id INTEGER PRIMARY KEY ASC, environment_name TEXT, system_packages TEXT,"
        " python_version TEXT)"
    )
    conn.execute("CREATE TABLE test_execution (id INTEGER PRIMARY KEY, environment_id INTEGER, note TEXT)")
    for env_id, env in enumerate(envs, start=1):
        conn.execute("INSERT INTO environment VALUES (?, ?, '', '3.14')", (env_id, env))
        conn.executemany("INSERT INTO test_execution (environment_id, note) VALUES (?, ?)", [(env_id, note)] * tests)
    conn.execute(f"PRAGMA user_version = {version}")
    conn.commit()
    conn.close()
    return path


def _db_note(path: Path) -> str:
    conn = sqlite3.connect(str(path))
    try:
        return conn.execute("SELECT note FROM test_execution LIMIT 1").fetchone()[0]
    finally:
        conn.close()


@pytest.fixture
def baseline_dir(tmp_path: Path) -> Iterator[Path]:
    """A checkout's baseline files under `tmp_path`, with testmon expecting schema 14."""
    with (
        patch.object(quality_gate, "TESTMON_DATA", tmp_path / ".testmondata"),
        patch.object(quality_gate, "SEED_SIDE", tmp_path / ".testmondata.next"),
        patch.object(quality_gate, "SEED_STATUS", tmp_path / ".testmondata.seed-status"),
        patch.object(quality_gate, "COVERAGE_DATA", tmp_path / ".coverage"),
        patch.object(quality_gate, "_testmon_schema_version", return_value=14),
    ):
        yield tmp_path


class TestBaselineProblem:
    """`_baseline_problem`: what makes a file usable as a baseline."""

    def test_a_healthy_baseline_has_no_problem_and_gains_no_sidecar(self, baseline_dir: Path) -> None:
        db = _testmon_db(baseline_dir / "db")
        assert quality_gate._baseline_problem(db) is None
        assert sorted(p.name for p in baseline_dir.iterdir()) == ["db"]

    def test_missing_file(self, baseline_dir: Path) -> None:
        assert "does not exist" in quality_gate._baseline_problem(baseline_dir / "db")

    def test_not_sqlite(self, baseline_dir: Path) -> None:
        db = baseline_dir / "db"
        db.write_bytes(b"not a sqlite database, but long enough to be read as one" * 100)
        assert "not a readable testmon database" in quality_gate._baseline_problem(db)

    def test_wrong_schema(self, baseline_dir: Path) -> None:
        assert "schema version 13" in quality_gate._baseline_problem(_testmon_db(baseline_dir / "db", version=13))

    def test_no_test_recorded(self, baseline_dir: Path) -> None:
        assert "records no test" in quality_gate._baseline_problem(_testmon_db(baseline_dir / "db", tests=0))

    def test_pending_write_ahead_log(self, baseline_dir: Path) -> None:
        db = _testmon_db(baseline_dir / "db")
        (baseline_dir / "db-wal").write_bytes(b"frames a killed run never checkpointed")
        assert "db-wal is not empty" in quality_gate._baseline_problem(db)

    def test_an_empty_write_ahead_log_is_fine(self, baseline_dir: Path) -> None:
        db = _testmon_db(baseline_dir / "db")
        (baseline_dir / "db-wal").write_bytes(b"")
        assert quality_gate._baseline_problem(db) is None

    def test_unknown_expected_schema(self, baseline_dir: Path) -> None:
        db = _testmon_db(baseline_dir / "db")
        with patch.object(quality_gate, "_testmon_schema_version", return_value=None):
            assert "not importable" in quality_gate._baseline_problem(db)


class TestSeedTestmon:
    """`seed_testmon` builds the next baseline aside and swaps it in on success."""

    @pytest.fixture(autouse=True)
    def _checkout(self, baseline_dir: Path) -> Iterator[None]:
        self.root = baseline_dir
        self.current = _testmon_db(baseline_dir / ".testmondata", note="old")

        def harness_copies(token: str) -> tuple[int | None, str | None]:
            """QS-547 R5-20: the harness step stubbed as a green run that copies the product file."""
            if (quality_gate._read_seed_marker() or {}).get("token") != token:
                return None, None
            shutil.copyfile(quality_gate.SEED_SIDE, quality_gate._harness_seed_path())
            return 0, None

        with (
            patch.object(quality_gate, "_testmon_available", return_value=True),
            patch.object(quality_gate, "_build_seed_testmon_cmd", return_value=["SEED_CMD"]),
            patch.object(quality_gate, "_seed_harness", side_effect=harness_copies),
        ):
            yield

    def _marker(self) -> dict:
        return json.loads(quality_gate.SEED_STATUS.read_text())

    def _pytest_writes_side(self, rc: int = 0, seen: dict | None = None):
        """A `_stream_pytest` that leaves a new baseline in the side file, as testmon would."""

        def fake(cmd: list[str], total_tests: int | None = None, env: dict[str, str] | None = None) -> dict:
            if seen is not None:
                seen.update(cmd=cmd, total_tests=total_tests, env=env, marker=self._marker())
                seen["current_during_run"] = _db_note(self.current)
            _testmon_db(quality_gate.SEED_SIDE, note="new")
            return {"returncode": rc}

        return fake

    @pytest.mark.parametrize("rc", [0, 1], ids=["clean", "test-failures"])
    def test_a_completed_run_replaces_the_baseline(self, rc: int) -> None:
        (self.root / ".testmondata-wal").write_bytes(b"the old baseline's log")
        (self.root / ".coverage").write_text("accumulated on the old baseline")
        with patch.object(quality_gate, "_stream_pytest", side_effect=self._pytest_writes_side(rc)):
            assert quality_gate.seed_testmon() == 0
        assert _db_note(self.current) == "new"
        # Nothing of the old baseline, of the side file or of the old coverage is left.
        assert sorted(p.name for p in self.root.glob(".testmondata*")) == [
            ".testmondata",
            ".testmondata.seed-status",
            ".testmondata.seed-status.lock",
        ]
        assert not (self.root / ".coverage").exists()
        marker = self._marker()
        assert (marker["state"], marker["returncode"], marker["harness_returncode"]) == ("ok", rc, 0)
        assert "finished" in marker and "started" in marker and "pid" not in marker

    def test_the_previous_baseline_serves_during_the_run(self) -> None:
        """The run writes the side file, named by a relative `TESTMON_DATAFILE`; the baseline is untouched meanwhile."""
        seen: dict = {}
        with patch.object(quality_gate, "_stream_pytest", side_effect=self._pytest_writes_side(seen=seen)):
            quality_gate.seed_testmon()
        assert seen["cmd"] == ["SEED_CMD"]
        assert seen["current_during_run"] == "old"
        # A name, not a path: a nested `pytest --testmon` run by a test in a scratch
        # directory inherits it, and must write there, never into the side baseline.
        assert seen["env"] == {"TESTMON_DATAFILE": ".testmondata.next"}
        assert seen["marker"]["state"] == "running" and seen["marker"]["pid"] == os.getpid()
        assert seen["total_tests"] is None  # the whole tree: `_stream_pytest` counts it

    def test_a_crashed_run_leaves_the_previous_baseline(self, capsys: pytest.CaptureFixture[str]) -> None:
        with patch.object(quality_gate, "_stream_pytest", side_effect=self._pytest_writes_side(rc=2)):
            assert quality_gate.seed_testmon() == 1
        assert _db_note(self.current) == "old"
        assert not quality_gate.SEED_SIDE.exists()
        marker = self._marker()
        assert marker["state"] == "incomplete" and marker["returncode"] == 2
        assert "pytest exited 2" in marker["problem"]
        assert "left as it was" in capsys.readouterr().err

    def test_an_unusable_side_baseline_is_not_installed(self) -> None:
        def empty_side(*_a: object, **_k: object) -> dict:
            _testmon_db(quality_gate.SEED_SIDE, tests=0)
            return {"returncode": 0}

        with patch.object(quality_gate, "_stream_pytest", side_effect=empty_side):
            assert quality_gate.seed_testmon() == 1
        assert _db_note(self.current) == "old"
        assert not quality_gate.SEED_SIDE.exists()
        assert "records no test" in self._marker()["problem"]

    def test_a_run_that_wrote_nothing_is_not_installed(self) -> None:
        with patch.object(quality_gate, "_stream_pytest", return_value={"returncode": 0}):
            assert quality_gate.seed_testmon() == 1
        assert _db_note(self.current) == "old"
        assert self._marker()["state"] == "incomplete"

    def test_what_a_killed_seed_left_is_removed_first(self) -> None:
        seen: dict = {}
        for name in (
            ".testmondata.next",
            ".testmondata.next-wal",
            ".testmondata.next-shm",
            ".testmondata.next.harness",
            ".testmondata.next.harness-wal",
        ):
            (self.root / name).write_bytes(b"left by a killed seed")

        def fake(*_a: object, **_k: object) -> dict:
            seen["leftovers"] = sorted(p.name for p in self.root.glob(".testmondata.next*"))
            _testmon_db(quality_gate.SEED_SIDE, note="new")
            return {"returncode": 0}

        with patch.object(quality_gate, "_stream_pytest", side_effect=fake):
            assert quality_gate.seed_testmon() == 0
        assert seen["leftovers"] == []
        assert _db_note(self.current) == "new"

    def test_a_preempted_seed_touches_nothing(self) -> None:
        """Another seed claimed the marker during the run: the baseline, the side file and the marker are its own."""

        def taken_over(*_a: object, **_k: object) -> dict:
            _testmon_db(quality_gate.SEED_SIDE, note="the winner's")
            quality_gate.SEED_STATUS.write_text(json.dumps({"state": "running", "token": "winner"}))
            return {"returncode": 0}

        with patch.object(quality_gate, "_stream_pytest", side_effect=taken_over):
            assert quality_gate.seed_testmon() == 1
        assert _db_note(self.current) == "old"
        assert _db_note(quality_gate.SEED_SIDE) == "the winner's"
        assert self._marker() == {"state": "running", "token": "winner"}

    def test_tooling_missing_skips_and_returns_3(self) -> None:
        with (
            patch.object(quality_gate, "_testmon_available", return_value=False),
            patch.object(quality_gate, "_stream_pytest") as mock_stream,
        ):
            assert quality_gate.seed_testmon() == 3
        mock_stream.assert_not_called()
        marker = self._marker()
        assert marker["state"] == "skipped" and "not importable" in marker["reason"]
        assert "pid" not in marker and len(marker["token"]) == 32
        assert _db_note(self.current) == "old"

    def test_seed_not_blocked_when_only_diff_cover_missing(self) -> None:
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=False) as mock_full,
            patch.object(quality_gate, "_stream_pytest", side_effect=self._pytest_writes_side()),
        ):
            assert quality_gate.seed_testmon() == 0
        mock_full.assert_not_called()

    def test_detached_records_the_process_group(self) -> None:
        seen: dict = {}
        with (
            patch.object(quality_gate, "_detach_session", return_value=555) as mock_detach,
            patch.object(quality_gate, "_stream_pytest", side_effect=self._pytest_writes_side(seen=seen)),
        ):
            assert quality_gate.seed_testmon(detached=True) == 0
        mock_detach.assert_called_once_with()
        assert seen["marker"]["pgid"] == 555

    def test_not_detached_keeps_the_session(self) -> None:
        with (
            patch.object(quality_gate, "_detach_session") as mock_detach,
            patch.object(quality_gate, "_stream_pytest", side_effect=self._pytest_writes_side()),
        ):
            assert quality_gate.seed_testmon() == 0
        mock_detach.assert_not_called()

    def test_preempts_a_seed_still_running(self) -> None:
        with (
            patch.object(quality_gate, "_find_running_predecessor", return_value=(42, 40)),
            patch.object(quality_gate, "_terminate_process_group") as mock_kill,
            patch.object(quality_gate, "_stream_pytest", side_effect=self._pytest_writes_side()),
        ):
            assert quality_gate.seed_testmon() == 0
        mock_kill.assert_called_once_with(40, 42)


class TestSeedTestmonCmd:
    def test_seed_cmd_parallelizes_with_xdist(self) -> None:
        """Seeding is the heaviest testmon pass, so it runs under -n auto."""
        with patch.object(quality_gate, "_pytest_workers", return_value="auto"):
            cmd = quality_gate._build_seed_testmon_cmd()
        assert cmd[:6] == [quality_gate.VENV_PYTHON, "-m", "pytest", "--testmon", "--ignore=tests/qs", "-q"]
        assert cmd[cmd.index("-n") + 1] == "auto"

    def test_seed_cmd_serial_without_xdist(self) -> None:
        with patch.object(quality_gate, "_pytest_workers", return_value=None):
            cmd = quality_gate._build_seed_testmon_cmd()
        assert cmd == [quality_gate.VENV_PYTHON, "-m", "pytest", "--testmon", "--ignore=tests/qs", "-q"]

    def test_stream_pytest_adds_the_given_environment(self) -> None:
        seen: dict = {}

        class Recording(_fake_popen(run_stdout="1 passed in 0.1s\n")):  # type: ignore[misc]
            def __init__(self, cmd, **kwargs):  # type: ignore[no-untyped-def]
                seen.update(kwargs)
                super().__init__(cmd, **kwargs)

        with patch.object(quality_gate.subprocess, "Popen", Recording):
            quality_gate._stream_pytest(["pytest"], total_tests=1, env={"TESTMON_DATAFILE": ".testmondata.next"})
        assert seen["env"]["TESTMON_DATAFILE"] == ".testmondata.next"
        assert seen["env"]["COVERAGE_CORE"] == "sysmon"


class TestAdoptTestmon:
    """`adopt_testmon`: the worktree's baseline copied over the checkout's."""

    @pytest.fixture(autouse=True)
    def _checkout(self, baseline_dir: Path) -> None:
        self.root = baseline_dir
        self.current = _testmon_db(baseline_dir / ".testmondata", note="old")
        (baseline_dir / "worktree").mkdir()
        self.source = _testmon_db(baseline_dir / "worktree" / ".testmondata", note="worktree")

    def test_a_healthy_baseline_is_copied(self) -> None:
        (self.root / ".testmondata-wal").write_bytes(b"the old baseline's log")
        (self.root / ".coverage").write_text("accumulated on the old baseline")
        assert quality_gate.adopt_testmon(self.source) == 0
        assert _db_note(self.current) == "worktree"
        assert _db_note(self.source) == "worktree"  # a copy: the source stays
        assert sorted(p.name for p in self.root.glob(".testmondata*")) == [
            ".testmondata",
            ".testmondata.seed-status.lock",
        ]
        assert not (self.root / ".coverage").exists()
        assert sorted(p.name for p in (self.root / "worktree").iterdir()) == [".testmondata"]

    @pytest.mark.parametrize("damage", ["missing", "empty", "schema", "wal"])
    def test_an_unusable_source_is_refused(self, damage: str, capsys: pytest.CaptureFixture[str]) -> None:
        if damage == "missing":
            self.source.unlink()
        elif damage == "wal":
            self.source.with_name(".testmondata-wal").write_bytes(b"pending frames")
        else:
            self.source.unlink()
            _testmon_db(self.source, tests=0 if damage == "empty" else 3, version=14 if damage == "empty" else 9)
        assert quality_gate.adopt_testmon(self.source) == 1
        assert _db_note(self.current) == "old"
        assert "left as it was" in capsys.readouterr().err

    def test_refused_while_a_seed_runs_here(self) -> None:
        quality_gate.SEED_STATUS.write_text(json.dumps({"state": "running", "token": "t", "pid": os.getpid()}))
        assert quality_gate.adopt_testmon(self.source) == 1
        assert _db_note(self.current) == "old"

    def test_a_dead_seed_does_not_block_the_copy(self) -> None:
        quality_gate.SEED_STATUS.write_text(json.dumps({"state": "running", "token": "t", "pid": 42}))
        with patch.object(quality_gate, "_pid_alive", return_value=False):
            assert quality_gate.adopt_testmon(self.source) == 0
        assert _db_note(self.current) == "worktree"

    def test_refused_when_the_seed_lock_is_held(self) -> None:
        with patch.object(quality_gate, "_seed_lock", _fake_lock_factory(False)):
            assert quality_gate.adopt_testmon(self.source) == 1
        assert _db_note(self.current) == "old"

    def test_a_failed_copy_leaves_the_baseline(self) -> None:
        with patch.object(quality_gate.shutil, "copyfile", side_effect=OSError("disk full")):
            assert quality_gate.adopt_testmon(self.source) == 1
        assert _db_note(self.current) == "old"
        assert sorted(p.name for p in self.root.glob(".testmondata.next*")) == []


class TestWriteSeedStatus:
    """QS-286 AC#3: `_write_seed_status` is atomic + best-effort."""

    @pytest.fixture(autouse=True)
    def _redirect(self, tmp_path: Path):
        with patch.object(quality_gate, "SEED_STATUS", tmp_path / ".testmondata.seed-status"):
            yield

    def test_writes_state_and_fields_no_temp_leftover(self) -> None:
        quality_gate._write_seed_status("running", pid=7, started=1.5)
        marker = json.loads(quality_gate.SEED_STATUS.read_text())
        assert marker == {"state": "running", "pid": 7, "started": 1.5}
        tmp = quality_gate.SEED_STATUS.with_suffix(quality_gate.SEED_STATUS.suffix + ".tmp")
        assert not tmp.exists(), "temp sibling must be cleaned up after a successful write"

    def test_uses_atomic_os_replace(self) -> None:
        with patch.object(quality_gate.os, "replace") as mock_replace:
            quality_gate._write_seed_status("ok", returncode=0)
        mock_replace.assert_called_once()

    def test_best_effort_swallows_and_cleans_up_on_failure(self, capsys: pytest.CaptureFixture[str]) -> None:
        """A write failure must NOT raise (never abort the detached rebuild),
        the temp file must still be unlinked by the `finally`, AND a single
        diagnostic line is emitted (review-fix #02)."""

        def raiser(*_a, **_k):
            raise OSError("boom")

        with patch.object(quality_gate.os, "replace", side_effect=raiser):
            quality_gate._write_seed_status("ok", returncode=0)  # must not raise
        tmp = quality_gate.SEED_STATUS.with_suffix(quality_gate.SEED_STATUS.suffix + ".tmp")
        assert not tmp.exists()
        assert not quality_gate.SEED_STATUS.exists()  # replace never happened
        err = capsys.readouterr().err
        assert "could not write status marker" in err
        assert "boom" in err  # the swallowed exception is surfaced for tracing


class TestPidAlive:
    """QS-286: `_pid_alive` maps os.kill(pid, 0) outcomes to liveness."""

    def test_dead_when_process_lookup_error(self) -> None:
        with patch.object(quality_gate.os, "kill", side_effect=ProcessLookupError):
            assert quality_gate._pid_alive(999999) is False

    def test_alive_when_permission_error(self) -> None:
        with patch.object(quality_gate.os, "kill", side_effect=PermissionError):
            assert quality_gate._pid_alive(1) is True

    def test_alive_on_success(self) -> None:
        with patch.object(quality_gate.os, "kill", return_value=None) as mock_kill:
            assert quality_gate._pid_alive(1234) is True
        mock_kill.assert_called_once_with(1234, 0)

    # review-fix #04: `_pid_alive` is total — an untrusted pid that makes
    # os.kill raise anything other than PermissionError is treated as dead,
    # never propagating out of the read-only status query.
    @pytest.mark.parametrize("exc", [OverflowError, ValueError, TypeError], ids=["overflow", "value", "type"])
    def test_dead_on_other_os_kill_errors(self, exc: type[Exception]) -> None:
        with patch.object(quality_gate.os, "kill", side_effect=exc):
            assert quality_gate._pid_alive(10**19) is False

    def test_out_of_range_pid_is_dead_no_raise(self) -> None:
        """Real os.kill: a pid beyond pid_t (10**19) raises OverflowError, which
        `_pid_alive` swallows → dead (no patching of the syscall)."""
        assert quality_gate._pid_alive(10**19) is False


# --- The seed's marker, lock and preemption ---


import contextlib as _contextlib  # noqa: E402 — local alias for the fake-lock helper


@_contextlib.contextmanager
def _fake_lock(acquired: bool):
    """A stand-in for `quality_gate._seed_lock()` yielding a fixed acquired flag."""
    yield acquired


def _fake_lock_factory(acquired: bool):
    """Return a no-arg callable producing a `_fake_lock(acquired)` context manager."""
    return lambda: _fake_lock(acquired)


class TestReadSeedMarker:
    """QS-299: `_read_seed_marker` — tolerant JSON-object reader (None otherwise)."""

    @pytest.fixture(autouse=True)
    def _redirect(self, tmp_path: Path):
        with patch.object(quality_gate, "SEED_STATUS", tmp_path / ".testmondata.seed-status"):
            yield

    def test_missing_returns_none(self) -> None:
        assert quality_gate._read_seed_marker() is None

    def test_unparseable_returns_none(self) -> None:
        quality_gate.SEED_STATUS.write_text("{not json")
        assert quality_gate._read_seed_marker() is None

    @pytest.mark.parametrize("payload", [5, "x", None, [1], 3.14], ids=["int", "str", "null", "arr", "float"])
    def test_non_dict_returns_none(self, payload: object) -> None:
        quality_gate.SEED_STATUS.write_text(json.dumps(payload))
        assert quality_gate._read_seed_marker() is None

    def test_valid_dict_returned(self) -> None:
        quality_gate.SEED_STATUS.write_text(json.dumps({"state": "ok", "token": "t"}))
        assert quality_gate._read_seed_marker() == {"state": "ok", "token": "t"}


class TestSeedLock:
    """QS-299: `_seed_lock` — best-effort advisory lock (yields acquired flag)."""

    @pytest.fixture(autouse=True)
    def _redirect(self, tmp_path: Path):
        with patch.object(quality_gate, "SEED_STATUS", tmp_path / ".testmondata.seed-status"):
            yield

    def test_lock_path_tracks_seed_status(self) -> None:
        assert quality_gate._seed_lock_path() == quality_gate.SEED_STATUS.with_suffix(
            quality_gate.SEED_STATUS.suffix + ".lock"
        )

    def test_acquires_when_free(self) -> None:
        with quality_gate._seed_lock() as locked:
            assert locked is True

    def test_yields_false_when_the_lock_stays_held(self) -> None:
        with (
            patch.object(quality_gate, "_SEED_LOCK_WAIT_S", 0.0),
            patch.object(quality_gate.fcntl, "flock", side_effect=OSError("busy")),
            quality_gate._seed_lock() as locked,
        ):
            assert locked is False

    def test_waits_for_a_lock_that_is_released(self) -> None:
        """A seed that starts while another one swaps its baseline in waits for the swap."""
        holder = open(quality_gate._seed_lock_path(), "a", encoding="utf-8")  # noqa: SIM115
        quality_gate.fcntl.flock(holder.fileno(), quality_gate.fcntl.LOCK_EX)
        released: list[float] = []

        def release() -> None:
            time.sleep(0.3)
            released.append(time.monotonic())
            quality_gate.fcntl.flock(holder.fileno(), quality_gate.fcntl.LOCK_UN)

        thread = threading.Thread(target=release)
        thread.start()
        try:
            with quality_gate._seed_lock() as locked:
                acquired_at = time.monotonic()
                assert locked is True
        finally:
            thread.join()
            holder.close()
        assert released and acquired_at >= released[0]

    def test_yields_false_when_lockfile_unopenable(self, tmp_path: Path) -> None:
        bad = tmp_path / "nonexistent-dir" / "x.seed-status"
        with (
            patch.object(quality_gate, "SEED_STATUS", bad),
            quality_gate._seed_lock() as locked,
        ):
            assert locked is False

    def test_releases_and_propagates_body_exception(self) -> None:
        """A body exception must propagate (lock still released via finally)."""
        with pytest.raises(ValueError):  # noqa: PT011
            with quality_gate._seed_lock() as locked:
                assert locked is True
                raise ValueError("boom")
        # Lock is free again — can re-acquire.
        with quality_gate._seed_lock() as locked:
            assert locked is True


class TestDetachSession:
    """QS-299 AC#4: `_detach_session` — setsid + pgid-when-group-leader."""

    def test_records_pgid_on_setsid_success(self) -> None:
        with (
            patch.object(quality_gate.os, "setsid") as mock_setsid,
            patch.object(quality_gate.os, "getpgrp", return_value=4242),
            patch.object(quality_gate.os, "getpid", return_value=4242),
        ):
            assert quality_gate._detach_session() == 4242
        mock_setsid.assert_called_once_with()

    def test_records_pgid_on_setsid_eperm_already_leader(self) -> None:
        """setsid raises EPERM when we already lead a group — still record it."""
        with (
            patch.object(quality_gate.os, "setsid", side_effect=OSError("EPERM")),
            patch.object(quality_gate.os, "getpgrp", return_value=99),
            patch.object(quality_gate.os, "getpid", return_value=99),
        ):
            assert quality_gate._detach_session() == 99

    def test_no_pgid_when_not_group_leader(self) -> None:
        with (
            patch.object(quality_gate.os, "setsid"),
            patch.object(quality_gate.os, "getpgrp", return_value=1),
            patch.object(quality_gate.os, "getpid", return_value=2),
        ):
            assert quality_gate._detach_session() is None


class TestTerminateProcessGroup:
    """QS-299 AC#3: `_terminate_process_group` — killpg-when-pgid else kill; best-effort."""

    def test_killpg_when_pgid(self) -> None:
        with patch.object(quality_gate.os, "killpg") as mock_killpg:
            quality_gate._terminate_process_group(500, 501)
        mock_killpg.assert_called_once_with(500, signal.SIGTERM)

    def test_kill_when_no_pgid(self) -> None:
        with patch.object(quality_gate.os, "kill") as mock_kill:
            quality_gate._terminate_process_group(None, 777)
        mock_kill.assert_called_once_with(777, signal.SIGTERM)

    @pytest.mark.parametrize(
        "exc", [ProcessLookupError, PermissionError, OverflowError, ValueError, TypeError, OSError]
    )
    def test_best_effort_never_raises(self, exc: type[Exception]) -> None:
        with patch.object(quality_gate.os, "killpg", side_effect=exc):
            quality_gate._terminate_process_group(1, 2)  # must not raise
        with patch.object(quality_gate.os, "kill", side_effect=exc):
            quality_gate._terminate_process_group(None, 2)  # must not raise

    def test_emits_one_diagnostic(self, capsys: pytest.CaptureFixture[str]) -> None:
        with patch.object(quality_gate.os, "killpg"):
            quality_gate._terminate_process_group(3, 4)
        assert "preempting previous baseline refresh" in capsys.readouterr().err


class TestFindRunningPredecessor:
    """QS-299: `_find_running_predecessor` selection rules."""

    @pytest.fixture(autouse=True)
    def _redirect(self, tmp_path: Path):
        with patch.object(quality_gate, "SEED_STATUS", tmp_path / ".testmondata.seed-status"):
            yield

    def _write(self, marker: object) -> None:
        quality_gate.SEED_STATUS.write_text(json.dumps(marker))

    def test_none_when_no_marker(self) -> None:
        assert quality_gate._find_running_predecessor("me") is None

    def test_live_foreign_running_returns_pid_pgid(self) -> None:
        self._write({"state": "running", "token": "other", "pid": 42, "pgid": 40})
        with patch.object(quality_gate, "_pid_alive", return_value=True):
            assert quality_gate._find_running_predecessor("me") == (42, 40)

    def test_no_pgid_field_returns_pid_none(self) -> None:
        self._write({"state": "running", "token": "other", "pid": 42})
        with patch.object(quality_gate, "_pid_alive", return_value=True):
            assert quality_gate._find_running_predecessor("me") == (42, None)

    def test_same_token_returns_none(self) -> None:
        self._write({"state": "running", "token": "me", "pid": 42})
        with patch.object(quality_gate, "_pid_alive", return_value=True):
            assert quality_gate._find_running_predecessor("me") is None

    def test_dead_pid_returns_none(self) -> None:
        self._write({"state": "running", "token": "other", "pid": 42})
        with patch.object(quality_gate, "_pid_alive", return_value=False):
            assert quality_gate._find_running_predecessor("me") is None

    def test_non_running_state_returns_none(self) -> None:
        self._write({"state": "ok", "token": "other", "pid": 42})
        assert quality_gate._find_running_predecessor("me") is None

    @pytest.mark.parametrize("pid", [None, "x", 0, -1, True, 1.5], ids=["none", "str", "zero", "neg", "bool", "float"])
    def test_bad_pid_returns_none(self, pid: object) -> None:
        self._write({"state": "running", "token": "other", "pid": pid})
        assert quality_gate._find_running_predecessor("me") is None

    @pytest.mark.parametrize("pgid", [0, -1, True, "x", 1.5], ids=["zero", "neg", "bool", "str", "float"])
    def test_bad_pgid_falls_back_to_none(self, pgid: object) -> None:
        self._write({"state": "running", "token": "other", "pid": 42, "pgid": pgid})
        with patch.object(quality_gate, "_pid_alive", return_value=True):
            assert quality_gate._find_running_predecessor("me") == (42, None)


class TestClaimAndPreempt:
    """QS-299 AC#3: read→claim→kill under the lock; lock-fail skips preemption."""

    @pytest.fixture(autouse=True)
    def _redirect(self, tmp_path: Path):
        with patch.object(quality_gate, "SEED_STATUS", tmp_path / ".testmondata.seed-status"):
            yield

    def _marker(self) -> dict:
        return json.loads(quality_gate.SEED_STATUS.read_text())

    def test_claims_and_preempts_in_order(self) -> None:
        order: list[str] = []
        with (
            patch.object(quality_gate, "_seed_lock", _fake_lock_factory(True)),
            patch.object(quality_gate, "_find_running_predecessor", return_value=(42, 40)),
            patch.object(
                quality_gate,
                "_write_seed_status",
                side_effect=lambda *a, **k: order.append("claim"),
            ),
            patch.object(
                quality_gate,
                "_terminate_process_group",
                side_effect=lambda *a, **k: order.append("kill"),
            ) as mock_kill,
        ):
            quality_gate._claim_and_preempt("me", 100, 90, 1.0)
        assert order == ["claim", "kill"], "claim must be written BEFORE the kill"
        mock_kill.assert_called_once_with(40, 42)

    def test_no_predecessor_no_kill(self) -> None:
        with (
            patch.object(quality_gate, "_seed_lock", _fake_lock_factory(True)),
            patch.object(quality_gate, "_find_running_predecessor", return_value=None),
            patch.object(quality_gate, "_terminate_process_group") as mock_kill,
        ):
            quality_gate._claim_and_preempt("me", 100, 90, 1.0)
        mock_kill.assert_not_called()
        marker = self._marker()
        assert marker["state"] == "running" and marker["token"] == "me"
        assert marker["pid"] == 100 and marker["pgid"] == 90

    def test_no_pgid_field_when_pgid_none(self) -> None:
        with (
            patch.object(quality_gate, "_seed_lock", _fake_lock_factory(True)),
            patch.object(quality_gate, "_find_running_predecessor", return_value=None),
        ):
            quality_gate._claim_and_preempt("me", 100, None, 1.0)
        assert "pgid" not in self._marker()

    def test_lock_busy_skips_preemption_but_claims(self, capsys: pytest.CaptureFixture[str]) -> None:
        with (
            patch.object(quality_gate, "_seed_lock", _fake_lock_factory(False)),
            patch.object(quality_gate, "_find_running_predecessor") as mock_find,
            patch.object(quality_gate, "_terminate_process_group") as mock_kill,
        ):
            quality_gate._claim_and_preempt("me", 100, 90, 1.0)
        mock_find.assert_not_called()
        mock_kill.assert_not_called()
        assert self._marker()["state"] == "running"
        assert "skipping preemption" in capsys.readouterr().err


class TestFinishSeed:
    """`_finish_seed`: only the seed that still owns the marker installs and writes it."""

    def test_owner_installs_and_marks_ok(self, baseline_dir: Path) -> None:
        current = _testmon_db(baseline_dir / ".testmondata", note="old")
        _testmon_db(quality_gate.SEED_SIDE, note="new")
        quality_gate.SEED_STATUS.write_text(json.dumps({"state": "running", "token": "me"}))
        assert quality_gate._finish_seed("me", None, quality_gate.SEED_SIDE, returncode=0) is True
        assert _db_note(current) == "new"
        marker = json.loads(quality_gate.SEED_STATUS.read_text())
        assert isinstance(marker.pop("finished"), float)
        assert marker == {"state": "ok", "token": "me", "returncode": 0}

    def test_the_harness_copy_is_installed_and_the_product_file_removed(self, baseline_dir: Path) -> None:
        current = _testmon_db(baseline_dir / ".testmondata", note="old")
        _testmon_db(quality_gate.SEED_SIDE, note="product")
        copy = _testmon_db(quality_gate._harness_seed_path(), note="both", envs=("default", "harness"))
        (baseline_dir / f"{copy.name}-shm").write_bytes(b"")
        quality_gate.SEED_STATUS.write_text(json.dumps({"state": "running", "token": "me"}))
        assert quality_gate._finish_seed("me", None, copy, returncode=0, harness_returncode=0) is True
        assert _db_note(current) == "both"
        assert sorted(p.name for p in baseline_dir.glob(".testmondata.next*")) == []

    def test_the_product_file_is_installed_and_the_copy_removed(self, baseline_dir: Path) -> None:
        current = _testmon_db(baseline_dir / ".testmondata", note="old")
        _testmon_db(quality_gate.SEED_SIDE, note="product")
        _testmon_db(quality_gate._harness_seed_path(), note="both")
        quality_gate.SEED_STATUS.write_text(json.dumps({"state": "running", "token": "me"}))
        assert quality_gate._finish_seed("me", None, quality_gate.SEED_SIDE, harness_returncode=2) is True
        assert _db_note(current) == "product"
        assert sorted(p.name for p in baseline_dir.glob(".testmondata.next*")) == []

    def test_nothing_to_install_is_a_problem(self, baseline_dir: Path) -> None:
        current = _testmon_db(baseline_dir / ".testmondata", note="old")
        quality_gate.SEED_STATUS.write_text(json.dumps({"state": "running", "token": "me"}))
        assert quality_gate._finish_seed("me", None, None) is False
        assert _db_note(current) == "old"
        assert json.loads(quality_gate.SEED_STATUS.read_text())["problem"] == "nothing to install"

    def test_owner_with_a_problem_drops_the_side_file(self, baseline_dir: Path) -> None:
        current = _testmon_db(baseline_dir / ".testmondata", note="old")
        _testmon_db(quality_gate.SEED_SIDE, note="new")
        _testmon_db(quality_gate._harness_seed_path(), note="new")
        quality_gate.SEED_STATUS.write_text(json.dumps({"state": "running", "token": "me"}))
        assert quality_gate._finish_seed("me", "pytest exited 3", returncode=3) is False
        assert _db_note(current) == "old"
        assert not quality_gate.SEED_SIDE.exists()
        assert not quality_gate._harness_seed_path().exists()
        marker = json.loads(quality_gate.SEED_STATUS.read_text())
        assert isinstance(marker.pop("finished"), float)
        assert marker == {"state": "incomplete", "token": "me", "problem": "pytest exited 3", "returncode": 3}

    @pytest.mark.parametrize("marker", [{"state": "running", "token": "winner"}, None], ids=["foreign", "missing"])
    def test_non_owner_touches_nothing(self, baseline_dir: Path, marker: dict | None) -> None:
        current = _testmon_db(baseline_dir / ".testmondata", note="old")
        _testmon_db(quality_gate.SEED_SIDE, note="the winner's")
        _testmon_db(quality_gate._harness_seed_path(), note="the winner's")
        if marker is not None:
            quality_gate.SEED_STATUS.write_text(json.dumps(marker))
        assert quality_gate._finish_seed("me", None, quality_gate.SEED_SIDE, returncode=0) is False
        assert _db_note(current) == "old"
        assert _db_note(quality_gate.SEED_SIDE) == "the winner's"
        assert _db_note(quality_gate._harness_seed_path()) == "the winner's"
        assert (json.loads(quality_gate.SEED_STATUS.read_text()) if marker else None) == marker

    def test_without_the_lock_nothing_is_installed(self, baseline_dir: Path) -> None:
        current = _testmon_db(baseline_dir / ".testmondata", note="old")
        _testmon_db(quality_gate.SEED_SIDE, note="new")
        quality_gate.SEED_STATUS.write_text(json.dumps({"state": "running", "token": "me"}))
        with patch.object(quality_gate, "_seed_lock", _fake_lock_factory(False)):
            assert quality_gate._finish_seed("me", None, quality_gate.SEED_SIDE) is False
        assert _db_note(current) == "old"
        assert json.loads(quality_gate.SEED_STATUS.read_text())["problem"] == "the seed lock is held"

    def test_a_failed_swap_is_a_problem(self, baseline_dir: Path) -> None:
        current = _testmon_db(baseline_dir / ".testmondata", note="old")
        _testmon_db(quality_gate.SEED_SIDE, note="new")
        quality_gate.SEED_STATUS.write_text(json.dumps({"state": "running", "token": "me"}))
        with patch.object(quality_gate, "_install_baseline", side_effect=OSError("read-only file system")):
            assert quality_gate._finish_seed("me", None, quality_gate.SEED_SIDE) is False
        assert _db_note(current) == "old"
        assert "read-only file system" in json.loads(quality_gate.SEED_STATUS.read_text())["problem"]


class TestBaselineCli:
    """`main()` wiring of --seed-testmon, --detached and --adopt-testmon."""

    @pytest.mark.parametrize("detached", [False, True])
    def test_seed_testmon_passes_detached(self, detached: bool) -> None:
        argv = ["quality_gate.py", "--seed-testmon", *(["--detached"] if detached else [])]
        with (
            patch("sys.argv", argv),
            patch.object(quality_gate, "seed_testmon", return_value=0) as mock_seed,
            pytest.raises(SystemExit),
        ):
            quality_gate.main()
        mock_seed.assert_called_once_with(detached=detached)

    @pytest.mark.parametrize("code", [0, 1])
    def test_adopt_testmon_passthrough(self, code: int, tmp_path: Path) -> None:
        source = tmp_path / ".testmondata"
        with (
            patch("sys.argv", ["quality_gate.py", "--adopt-testmon", str(source)]),
            patch.object(quality_gate, "adopt_testmon", return_value=code) as mock_adopt,
            patch.object(quality_gate, "full_run") as mock_full,
            pytest.raises(SystemExit) as exc,
        ):
            quality_gate.main()
        assert exc.value.code == code
        mock_adopt.assert_called_once_with(source)
        mock_full.assert_not_called()

    @pytest.mark.parametrize(
        "argv",
        [
            ["--detached"],
            ["--detached", "--impacted"],
            ["--detached", "--adopt-testmon", "x"],
            ["--seed-testmon", "--adopt-testmon", "x"],
            ["--adopt-testmon", "x", "--impacted"],
            ["--adopt-testmon", "x", "--quick", "tests/test_x.py"],
            ["--adopt-testmon", "x", "--ci", "lint"],
            ["--adopt-testmon"],
        ],
    )
    def test_usage_errors(self, argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
        with (
            patch("sys.argv", ["quality_gate.py", *argv]),
            patch.object(quality_gate, "seed_testmon") as mock_seed,
            patch.object(quality_gate, "adopt_testmon") as mock_adopt,
            patch.object(quality_gate, "check_impacted") as mock_impacted,
            pytest.raises(SystemExit) as exc,
        ):
            quality_gate.main()
        assert exc.value.code == 2
        capsys.readouterr()
        mock_seed.assert_not_called()
        mock_adopt.assert_not_called()
        mock_impacted.assert_not_called()


class TestImpactedCli:
    """`main()` wiring: short-circuit, exit-code passthrough, mutex."""

    # review-fix NH3: this table covers the codes `check_impacted` itself
    # returns (0/1/3/4). Exit code 2 (usage/mutex error) is raised by
    # `parser.error` BEFORE `check_impacted` runs, so its dedicated rows
    # live in `test_impacted_mutex_exits_2` and `test_seed_testmon_mutex_exits_2`
    # — together they give the "dedicated test per exit-code row" guarantee.
    @pytest.mark.parametrize("exit_code", [0, 1, 3, 4], ids=["pass", "fail", "tooling", "no-base"])
    def test_impacted_exits_with_check_impacted_code(self, exit_code: int) -> None:
        with (
            patch("sys.argv", ["quality_gate.py", "--impacted"]),
            patch.object(quality_gate, "check_impacted", return_value=exit_code) as mock_check,
            pytest.raises(SystemExit) as exc,
        ):
            quality_gate.main()
        assert exc.value.code == exit_code
        mock_check.assert_called_once_with()

    def test_impacted_mutex_exits_2(self, capsys: pytest.CaptureFixture[str]) -> None:
        with (
            patch("sys.argv", ["quality_gate.py", "--impacted", "--quick", "tests/test_x.py"]),
            pytest.raises(SystemExit) as exc,
        ):
            quality_gate.main()
        assert exc.value.code == 2
        assert "you cannot combine --impacted with" in capsys.readouterr().err

    @pytest.mark.parametrize(
        "conflict",
        [["--impacted"], ["--quick", "tests/test_x.py"]],
        ids=["impacted", "quick"],
    )
    def test_seed_testmon_mutex_exits_2(self, conflict: list[str], capsys: pytest.CaptureFixture[str]) -> None:
        """review-fix M1: --seed-testmon combined with any execution mode is a usage error."""
        with (
            patch("sys.argv", ["quality_gate.py", "--seed-testmon", *conflict]),
            patch.object(quality_gate, "seed_testmon") as mock_seed,
            patch.object(quality_gate, "check_impacted") as mock_impacted,
            pytest.raises(SystemExit) as exc,
        ):
            quality_gate.main()
        assert exc.value.code == 2
        assert "you cannot combine --seed-testmon with" in capsys.readouterr().err
        # The conflicting request must NOT silently execute either mode.
        mock_seed.assert_not_called()
        mock_impacted.assert_not_called()

    @pytest.mark.parametrize("seed_code", [0, 3], ids=["ok", "tooling-missing"])
    def test_seed_testmon_cli_passthrough(self, seed_code: int) -> None:
        with (
            patch("sys.argv", ["quality_gate.py", "--seed-testmon"]),
            patch.object(quality_gate, "seed_testmon", return_value=seed_code) as mock_seed,
            patch.object(quality_gate, "full_run") as mock_scope,
            pytest.raises(SystemExit) as exc,
        ):
            quality_gate.main()
        assert exc.value.code == seed_code
        mock_seed.assert_called_once_with(detached=False)
        mock_scope.assert_not_called()


class TestImpactedDeps:
    """Regression guards for requirements_test.txt + .gitignore (AC#1)."""

    def test_testmon_and_diff_cover_pinned(self) -> None:
        reqs = (Path(__file__).resolve().parent.parent / "requirements_test.txt").read_text()
        assert "pytest-testmon==" in reqs
        assert "diff-cover==" in reqs

    def test_testmondata_gitignored(self) -> None:
        gi = (Path(__file__).resolve().parent.parent / ".gitignore").read_text()
        assert any(line.strip() == ".testmondata" for line in gi.splitlines())

    def test_seed_status_gitignored(self) -> None:
        """QS-286 AC#8: exact `.testmondata.seed-status` line (matches the
        exact-match `.testmondata` convention, not a glob)."""
        gi = (Path(__file__).resolve().parent.parent / ".gitignore").read_text()
        assert any(line.strip() == ".testmondata.seed-status" for line in gi.splitlines())

    @pytest.mark.parametrize(
        "name",
        [
            ".testmondata.next",
            ".testmondata.next-wal",
            ".testmondata.next.copy",
            ".testmondata.next.harness",
            ".testmondata.next.harness-wal",
        ],
    )
    def test_side_baseline_gitignored(self, name: str) -> None:
        """A seed in flight must not make the checkout look dirty: a release and finish-task refuse a dirty tree."""
        root = Path(__file__).resolve().parent.parent
        result = subprocess.run(["git", "check-ignore", "-q", name], cwd=str(root), check=False)
        assert result.returncode == 0


def _run_testmon(
    repo: Path, *args: str, cov: bool = False, xml: Path | None = None
) -> subprocess.CompletedProcess[str]:
    """Run `pytest --testmon` in an isolated subprocess inside `repo`.

    Plugin autoload is disabled so the host's pytest-homeassistant /
    asyncio plugin stack can't crash collection in the throwaway repo;
    testmon (and pytest-cov when measuring) are loaded explicitly.
    cacheprovider is a pytest builtin and stays loaded.
    """
    env = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    # Inside a seed run, `TESTMON_DATAFILE` names the side baseline: these
    # tests are about `<repo>/.testmondata`.
    env.pop("TESTMON_DATAFILE", None)
    cmd = [quality_gate.VENV_PYTHON, "-m", "pytest", "--testmon", "-q", "-p", "testmon.pytest_testmon", *args]
    if cov:
        assert xml is not None
        cmd += ["-p", "pytest_cov", "--cov=pkg", "--cov-report=", f"--cov-report=xml:{xml}"]
    return subprocess.run(cmd, cwd=str(repo), capture_output=True, text=True, env=env)


def _selected_count(result: subprocess.CompletedProcess[str]) -> int:
    """Parse the number of tests testmon actually ran from pytest output."""
    out = result.stdout
    if "no tests ran" in out:
        return 0
    m = re.search(r"(\d+) passed", out)
    return int(m.group(1)) if m else -1


@pytest.mark.integration
class TestImpactedIntegrationRealTestmon:
    """AC#5/#6/#7: genuine testmon block-fingerprinting in a throwaway repo.

    These exercise REAL pytest-testmon + diff-cover (no mocks) to prove
    the correctness basis of `--impacted`: a changed line is "covered"
    iff a selected test ran it, and testmon selects a superset of the
    tests that cover the diff.
    """

    @pytest.fixture
    def repo(self, tmp_path: Path) -> Path:
        if not quality_gate._impacted_tooling_available():
            pytest.skip("pytest-testmon / diff-cover not importable")
        repo = tmp_path / "repo"
        (repo / "pkg").mkdir(parents=True)
        (repo / "tests").mkdir()
        (repo / "pkg" / "__init__.py").write_text("")
        (repo / "pkg" / "calc.py").write_text("X = 1\n\n\ndef add(a, b):\n    return a + b\n")
        (repo / "pkg" / "isolated_const.py").write_text("UNUSED = 1\n")
        (repo / "tests" / "test_calc.py").write_text(
            "from pkg.calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n"
        )
        for args in (
            ["init", "-q"],
            ["config", "user.email", "t@t.co"],
            ["config", "user.name", "t"],
            ["add", "-A"],
            ["commit", "-qm", "base"],
        ):
            subprocess.run(["git", *args], cwd=str(repo), check=True, capture_output=True, text=True)
        # Seed the testmon baseline (selects all → records coverage).
        seed = _run_testmon(repo)
        assert _selected_count(seed) == 1, seed.stdout + seed.stderr
        return repo

    def test_noop_selects_zero(self, repo: Path) -> None:
        """Nothing changed since the seed → testmon selects zero tests."""
        assert _selected_count(_run_testmon(repo)) == 0

    def test_edit_to_uncovered_code_selects_zero(self, repo: Path) -> None:
        """AC#5: a new constant in a module no test exercises selects zero."""
        (repo / "pkg" / "isolated_const.py").write_text("UNUSED = 1\nNEW_CONST = 2\n")
        assert _selected_count(_run_testmon(repo)) == 0

    def test_edit_to_covered_code_reselects_its_test(self, repo: Path) -> None:
        """Superset property: editing a covered function reselects its test."""
        (repo / "pkg" / "calc.py").write_text("X = 1\n\n\ndef add(a, b):\n    return a + b + 0\n")
        assert _selected_count(_run_testmon(repo)) == 1

    def test_new_untested_function_fails_diff_cover(self, repo: Path) -> None:
        """AC#6: a new untested function → 0% on the new lines → diff-cover fails."""
        base = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(repo), check=True, capture_output=True, text=True
        ).stdout.strip()
        (repo / "pkg" / "calc.py").write_text(
            "X = 1\n\n\ndef add(a, b):\n    return a + b\n\n\ndef untested(z):\n    return z * 99\n"
        )
        subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True, capture_output=True, text=True)
        subprocess.run(["git", "commit", "-qm", "untested"], cwd=str(repo), check=True, capture_output=True, text=True)
        xml = repo / "coverage.xml"
        _run_testmon(repo, cov=True, xml=xml)
        assert xml.exists()
        dc = subprocess.run(
            [*quality_gate._DIFF_COVER_CMD, str(xml), f"--compare-branch={base}", "--fail-under=100"],
            cwd=str(repo),
            capture_output=True,
            text=True,
        )
        assert dc.returncode != 0, f"diff-cover should fail on the untested function:\n{dc.stdout}"

    def test_untracked_new_file_fails_only_with_include_untracked(self, repo: Path) -> None:
        """review-fix SF-A (#04): a brand-new UNTRACKED file with an uncovered function.

        Proves the dominant inner-loop case (new code starts untracked):
        without `--include-untracked` diff-cover scores a vacuous 100% PASS;
        with it (the argv `_build_diff_cover_cmd` now emits) it FAILs.
        """
        base = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(repo), check=True, capture_output=True, text=True
        ).stdout.strip()
        # New file, NEVER `git add`-ed, with an untested function.
        (repo / "pkg" / "untracked_mod.py").write_text("def untracked_fn(z):\n    return z * 99\n")
        xml = repo / "coverage.xml"
        _run_testmon(repo, cov=True, xml=xml)
        assert xml.exists()

        def _dc(*extra: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [
                    *quality_gate._DIFF_COVER_CMD,
                    str(xml),
                    f"--compare-branch={base}",
                    *extra,
                    "--fail-under=100",
                ],
                cwd=str(repo),
                capture_output=True,
                text=True,
            )

        # Without the flag: untracked file ignored → vacuous PASS (the bug).
        assert _dc().returncode == 0
        # With the flag (what we now emit): the uncovered new lines FAIL.
        assert _dc("--include-untracked").returncode != 0

    def test_corrupt_db_selects_all(self, repo: Path) -> None:
        """AC#7: a corrupt .testmondata → fail-safe deletes it → select-all."""
        db = repo / ".testmondata"
        db.write_bytes(b"not a sqlite database")
        # Mirror check_impacted's fail-safe against the throwaway DB.
        with patch.object(quality_gate, "TESTMON_DATA", db):
            quality_gate._ensure_testmon_db_safe()
        assert not db.exists()
        # With the corrupt DB gone, testmon rebuilds and selects all tests.
        assert _selected_count(_run_testmon(repo)) == 1


@pytest.mark.integration
class TestSeedIntegrationRealTestmon:
    """A real `--seed-testmon` in a throwaway checkout: real pytest, real testmon, xdist workers."""

    def test_the_seed_builds_aside_then_replaces(self, tmp_path: Path) -> None:
        if not quality_gate._testmon_available() or not quality_gate._has_xdist():
            pytest.skip("pytest-testmon / pytest-xdist not importable")
        repo = tmp_path / "repo"
        (repo / "scripts" / "qs").mkdir(parents=True)
        for name in ("quality_gate.py", "targets.py"):
            shutil.copy2(SCRIPTS_DIR / name, repo / "scripts" / "qs" / name)
        (repo / "pkg").mkdir()
        (repo / "tests").mkdir()
        (repo / "pkg" / "__init__.py").write_text("")
        (repo / "pkg" / "calc.py").write_text("def add(a, b):\n    return a + b\n")
        (repo / "tests" / "test_calc.py").write_text(
            "from pkg.calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n"
        )
        # QS-547: a harness test, seeded in its own environment; the root pytest.ini puts the data at the root.
        (repo / "pytest.ini").write_text("[pytest]\n")
        (repo / "tests" / "qs").mkdir()
        (repo / "tests" / "qs" / "test_h.py").write_text(
            "from pkg.calc import add\n\n\ndef test_h():\n    assert add(2, 2) == 4\n"
        )
        # A test that writes down what a test sees while the seed runs.
        (repo / "tests" / "test_probe.py").write_text(
            "import os\nimport pathlib\n\n\n"
            "def test_probe():\n"
            "    root = pathlib.Path(__file__).parent.parent\n"
            "    datafile = os.environ.get('TESTMON_DATAFILE')\n"
            "    current = (root / '.testmondata').read_text()\n"
            "    (root / 'seen.txt').write_text(f'{datafile}|{current}')\n"
        )
        baseline = repo / ".testmondata"
        baseline.write_text("the previous baseline")
        env = {
            **os.environ,
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTEST_ADDOPTS": "-p testmon.pytest_testmon -p xdist.plugin",
        }
        env.pop("TESTMON_DATAFILE", None)
        seed = subprocess.run(
            [sys.executable, str(repo / "scripts" / "qs" / "quality_gate.py"), "--seed-testmon"],
            cwd=str(tmp_path),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert seed.returncode == 0, seed.stdout + seed.stderr
        # During the run the tests wrote the side file, and the previous baseline was still there.
        assert (repo / "seen.txt").read_text() == ".testmondata.next|the previous baseline"
        # After it, the baseline is the new one, alone.
        conn = sqlite3.connect(str(baseline))
        try:
            rows = conn.execute(
                "SELECT e.environment_name, count(*) FROM test_execution t"
                " JOIN environment e ON t.environment_id = e.id GROUP BY 1 ORDER BY 1"
            ).fetchall()
        finally:
            conn.close()
        assert rows == [("default", 2), ("harness", 1)]
        assert sorted(p.name for p in repo.glob(".testmondata*")) == [
            ".testmondata",
            ".testmondata.seed-status",
            ".testmondata.seed-status.lock",
        ]
        marker = json.loads((repo / ".testmondata.seed-status").read_text())
        assert (marker["state"], marker["returncode"], marker["harness_returncode"]) == ("ok", 0, 0)
        # AC-6: right after the seed, with no change, both passes select 0 tests.
        assert _selected_count(_run_testmon(repo, "--ignore=tests/qs")) == 0
        assert _selected_count(_run_testmon(repo, "tests/qs", "--confcutdir=tests/qs", "--testmon-env=harness")) == 0


@pytest.mark.integration
class TestImpactedSelfHealIntegration:
    """QS-283 AC#5: reproduce the killed-run testmon/coverage desync at the
    real `_run_testmon` + `.testmondata` level, then prove A4's recovery by
    calling `_rebuild_testmon_baseline` directly with the path constants
    patched to a throwaway repo — NOT by driving the full `check_impacted()`
    orchestrator (which would need the import-time `SRC_DIR`/`TESTS_DIR`
    repointed and plugin autoload disabled, neither expressible here).
    """

    def _feature_repo(self, tmp_path: Path) -> tuple[Path, str]:
        """A repo whose HEAD adds a COVERED `feature()` over a base commit.

        Returns `(repo, base_rev)` so diff-cover can score the feature's
        changed lines against the pre-feature base.
        """
        if not quality_gate._impacted_tooling_available():
            pytest.skip("pytest-testmon / diff-cover not importable")
        repo = tmp_path / "repo"
        (repo / "pkg").mkdir(parents=True)
        (repo / "tests").mkdir()
        (repo / "pkg" / "__init__.py").write_text("")
        (repo / "pkg" / "calc.py").write_text("def add(a, b):\n    return a + b\n")
        (repo / "tests" / "test_calc.py").write_text(
            "from pkg.calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n"
        )
        for args in (
            ["init", "-q"],
            ["config", "user.email", "t@t.co"],
            ["config", "user.name", "t"],
            ["add", "-A"],
            ["commit", "-qm", "base"],
        ):
            subprocess.run(["git", *args], cwd=str(repo), check=True, capture_output=True, text=True)
        base = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(repo), check=True, capture_output=True, text=True
        ).stdout.strip()
        # Add a COVERED feature + its test, then commit it.
        (repo / "pkg" / "calc.py").write_text(
            "def add(a, b):\n    return a + b\n\n\ndef feature(z):\n    return z * 2\n"
        )
        (repo / "tests" / "test_calc.py").write_text(
            "from pkg.calc import add, feature\n\n\n"
            "def test_add():\n    assert add(1, 2) == 3\n\n\n"
            "def test_feature():\n    assert feature(3) == 6\n"
        )
        for args in (["add", "-A"], ["commit", "-qm", "feature"]):
            subprocess.run(["git", *args], cwd=str(repo), check=True, capture_output=True, text=True)
        return repo, base

    @staticmethod
    def _diff_cover(repo: Path, xml: Path, base: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                *quality_gate._DIFF_COVER_CMD,
                str(xml),
                f"--compare-branch={base}",
                "--include-untracked",
                "--fail-under=100",
            ],
            cwd=str(repo),
            capture_output=True,
            text=True,
        )

    def test_desync_deadlocks_then_self_heal_recovers(self, tmp_path: Path) -> None:
        repo, base = self._feature_repo(tmp_path)
        xml = repo / "coverage.xml"
        # Seed the warm baseline: testmon records both tests + their coverage.
        assert _selected_count(_run_testmon(repo)) == 2

        # DESYNC: testmon is warm (thinks nothing changed) so a re-run selects
        # ZERO tests — but the coverage measured by that 0-test run does NOT
        # cover the committed `feature()` lines. diff-cover vs base therefore
        # FAILs, and testmon refuses to reselect: the deadlock a killed run
        # leaves behind (advanced .testmondata, lost coverage).
        deadlock = _run_testmon(repo, cov=True, xml=xml)
        assert _selected_count(deadlock) == 0, "warm baseline must select zero"
        assert xml.exists()
        assert self._diff_cover(repo, xml, base).returncode != 0, (
            "the desync must FAIL diff-cover (changed feature lines uncovered)"
        )

        # RECOVERY: A4's shared helper — purge the testmon DB + clear coverage
        # — with the path constants patched to this repo. Then a re-run
        # select-alls, re-covers the feature, and diff-cover PASSes.
        with (
            patch.object(quality_gate, "TESTMON_DATA", repo / ".testmondata"),
            patch.object(quality_gate, "COVERAGE_DATA", repo / ".coverage"),
            patch.object(quality_gate, "COVERAGE_XML", xml),
        ):
            quality_gate._rebuild_testmon_baseline()
        recovered = _run_testmon(repo, cov=True, xml=xml)
        assert _selected_count(recovered) == 2, "purged baseline must select-all"
        assert self._diff_cover(repo, xml, base).returncode == 0, (
            "after the rebuild the feature lines are covered → diff-cover PASS"
        )

    def test_genuinely_untested_function_still_fails_after_rebuild(self, tmp_path: Path) -> None:
        """A real coverage gap is NOT masked by the recovery: a committed
        function with no covering test still FAILs diff-cover after a rebuild +
        select-all (no false PASS)."""
        repo, base = self._feature_repo(tmp_path)
        xml = repo / "coverage.xml"
        # Add a genuinely UNTESTED function on top of the feature and commit it.
        (repo / "pkg" / "calc.py").write_text(
            "def add(a, b):\n    return a + b\n\n\n"
            "def feature(z):\n    return z * 2\n\n\n"
            "def untested(q):\n    return q - 1\n"
        )
        for args in (["add", "-A"], ["commit", "-qm", "untested"]):
            subprocess.run(["git", *args], cwd=str(repo), check=True, capture_output=True, text=True)
        with (
            patch.object(quality_gate, "TESTMON_DATA", repo / ".testmondata"),
            patch.object(quality_gate, "COVERAGE_DATA", repo / ".coverage"),
            patch.object(quality_gate, "COVERAGE_XML", xml),
        ):
            quality_gate._rebuild_testmon_baseline()
        assert _selected_count(_run_testmon(repo, cov=True, xml=xml)) == 2
        assert self._diff_cover(repo, xml, base).returncode != 0, (
            "a genuinely untested function must still FAIL after the rebuild"
        )


@pytest.mark.integration
class TestTestmonRelocationInvariant:
    """review-fix SF3: enforce the cross-worktree `.testmondata` relocation invariant.

    `worktree-setup.sh` COPIES `.testmondata` from the main worktree into
    a freshly-created one. The safety claim — "selects more, never fewer"
    — must be *enforced*, not just asserted in a comment: copying the DB
    across worktrees may never cause testmon to UNDER-select impacted
    tests. testmon keys on rootdir-relative paths + file-content
    checksums, so a relocated DB still reselects any file whose content
    differs from the baseline. This proves it with real testmon.
    """

    def _make_repo(self, root: Path, *, calc_body: str) -> Path:
        if not quality_gate._impacted_tooling_available():
            pytest.skip("pytest-testmon / diff-cover not importable")
        (root / "pkg").mkdir(parents=True)
        (root / "tests").mkdir()
        (root / "pkg" / "__init__.py").write_text("")
        (root / "pkg" / "calc.py").write_text(calc_body)
        (root / "tests" / "test_calc.py").write_text(
            "from pkg.calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n"
        )
        for args in (
            ["init", "-q"],
            ["config", "user.email", "t@t.co"],
            ["config", "user.name", "t"],
            ["add", "-A"],
            ["commit", "-qm", "base"],
        ):
            subprocess.run(["git", *args], cwd=str(root), check=True, capture_output=True, text=True)
        return root

    def test_relocated_db_with_changed_content_reselects_never_underselects(self, tmp_path: Path) -> None:
        base_body = "def add(a, b):\n    return a + b\n"
        # "main" worktree: seed the baseline against the original content.
        main = self._make_repo(tmp_path / "main", calc_body=base_body)
        seed = _run_testmon(main)
        assert _selected_count(seed) == 1, seed.stdout + seed.stderr
        # A noop re-run in the SAME repo selects zero (warm baseline).
        assert _selected_count(_run_testmon(main)) == 0

        # "worktree": identical repo, but the COVERED file has different
        # content than the seeded baseline. Relocate (copy) the DB in.
        work = self._make_repo(tmp_path / "work", calc_body="def add(a, b):\n    return a + b + 0\n")
        shutil.copy2(main / ".testmondata", work / ".testmondata")

        # Invariant: the relocated DB must NOT skip the test covering the
        # changed file — it reselects it (selects more, never fewer).
        selected = _selected_count(_run_testmon(work))
        assert selected == 1, (
            "relocated .testmondata under-selected a changed-content test "
            f"(got {selected}); the 'never fewer' invariant is violated"
        )


# --- QS-332 (B1): the lane check ---


_LANE_FACTORY_TASK = ["kind:feature", "target:factory"]
_LANE_PRODUCT_TASK = ["kind:bug", "target:product"]


def _patch_lane_issue(issue: int = 332, branch: str = "QS_332"):
    return patch.object(quality_gate, "_resolve_lane_issue", return_value=(issue, branch))


def _patch_lane_labels(labels: list[str] | None):
    return patch.object(quality_gate, "_fetch_lane_labels", return_value=labels)


def _patch_lane_files(paths: list[str] | None):
    """Patch the fail-closed lane change-set seam (review-fix #01: the
    lane check computes its own tracked-only, NUL-delimited change set —
    `None` means a git failure and must reach the fail-closed arm)."""
    return patch.object(quality_gate, "_change_set", return_value=paths)


class TestLaneCheckHelper:
    """`_check_lane_targets` — never exits, never prints (review R2-12);
    the result object carries `declaration_missing` / `warning` / `fyi`
    and each call site maps it."""

    def test_skips_silently_when_no_issue_resolvable(self) -> None:
        with (
            patch.object(quality_gate, "_resolve_lane_issue", return_value=None),
            patch.object(quality_gate, "_change_set") as files_mock,
        ):
            res = quality_gate._check_lane_targets()
        assert res == quality_gate.LaneCheckResult(None, None, None)
        # Review-fix #01: the change-set git calls only run once an issue
        # resolves — a non-task branch pays nothing.
        files_mock.assert_not_called()

    def test_missing_declaration_fails_with_backfill(self) -> None:
        with (
            _patch_lane_issue(),
            _patch_lane_labels(["bug"]),
            _patch_lane_files(["docs/workflow/x.md"]),
        ):
            res = quality_gate._check_lane_targets()
        assert res.declaration_missing is not None
        assert "gh issue edit 332 --add-label" in res.declaration_missing
        assert "<N>" not in res.declaration_missing
        assert res.warning is None

    def test_cross_target_diff_warns_and_lists_all_crossing_files(self) -> None:
        files = [
            "scripts/qs/x.py",
            "custom_components/quiet_solar/a.py",
            "tests/test_a.py",
            "docs/stories/QS-332.story.md",  # neutral — never listed
        ]
        with (
            _patch_lane_issue(),
            _patch_lane_labels(_LANE_FACTORY_TASK),
            _patch_lane_files(files),
        ):
            res = quality_gate._check_lane_targets()
        assert res.declaration_missing is None
        assert res.warning is not None
        assert "custom_components/quiet_solar/a.py" in res.warning
        assert "tests/test_a.py" in res.warning
        assert "docs/stories/QS-332.story.md" not in res.warning
        # The split recommendation ALWAYS prints — "substantial" is human
        # judgment, not a computed threshold (review R2-09).
        assert "split" in res.warning.lower()
        assert "verify these serve the declared factory purpose" in res.warning.lower()

    def test_no_crossing_means_no_warning(self) -> None:
        files = ["scripts/qs/x.py", "docs/workflow/lanes/bug-product.md", "README.md"]
        with (
            _patch_lane_issue(),
            _patch_lane_labels(_LANE_FACTORY_TASK),
            _patch_lane_files(files),
        ):
            res = quality_gate._check_lane_targets()
        assert res == quality_gate.LaneCheckResult(None, None, None)

    def test_unknown_paths_are_fyi_and_neutral_stays_silent(self) -> None:
        files = ["mystery.bin", "docs/stories/QS-332.story.md", "scripts/x.sh"]
        with (
            _patch_lane_issue(),
            _patch_lane_labels(_LANE_FACTORY_TASK),
            _patch_lane_files(files),
        ):
            res = quality_gate._check_lane_targets()
        assert res.fyi is not None
        assert "mystery.bin" in res.fyi
        assert "docs/stories/QS-332.story.md" not in res.fyi
        assert res.warning is None
        assert res.declaration_missing is None

    def test_lane_check_two_label_declaration(self) -> None:
        """QS-473 (AC-17): `kind:*` + `target:*` alone is a complete
        declaration — no `scale:*` label asked for — and the crossing check
        runs against its target."""
        with (
            _patch_lane_issue(),
            _patch_lane_labels(["kind:feature", "target:factory"]),
            _patch_lane_files(["custom_components/quiet_solar/a.py"]),
        ):
            res = quality_gate._check_lane_targets()
        assert res.declaration_missing is None
        assert res.warning is not None

    def test_lane_warning_points_to_the_lane_model(self) -> None:
        """QS-473 (AC-17, C15): the split recommendation names
        `docs/workflow/lane-model.md`."""
        with (
            _patch_lane_issue(),
            _patch_lane_labels(_LANE_PRODUCT_TASK),
            _patch_lane_files(["scripts/qs/x.py"]),
        ):
            res = quality_gate._check_lane_targets()
        assert res.warning is not None
        assert "docs/workflow/lane-model.md" in res.warning

    def test_gh_failure_local_warns_and_skips(self) -> None:
        with (
            _patch_lane_issue(),
            _patch_lane_labels(None),
            _patch_lane_files(["scripts/qs/x.py"]),
            patch.object(quality_gate, "_is_ci", return_value=False),
        ):
            res = quality_gate._check_lane_targets()
        assert res.declaration_missing is None
        assert res.warning is not None  # the skip notice rides the warning channel

    def test_gh_failure_in_ci_fails_closed(self) -> None:
        with (
            _patch_lane_issue(),
            _patch_lane_labels(None),
            _patch_lane_files(["scripts/qs/x.py"]),
            patch.object(quality_gate, "_is_ci", return_value=True),
        ):
            res = quality_gate._check_lane_targets()
        assert res.declaration_missing is not None

    @pytest.mark.parametrize("is_ci", [False, True], ids=["local", "ci"])
    def test_unknown_change_set_has_gh_failure_semantics(self, is_ci: bool) -> None:
        """`_impacted_early_exit_paths() is None` (git failure) is treated
        exactly like a `gh` failure: local warn+skip, CI fail closed."""
        with (
            _patch_lane_issue(),
            _patch_lane_labels(_LANE_FACTORY_TASK),
            _patch_lane_files(None),
            patch.object(quality_gate, "_is_ci", return_value=is_ci),
        ):
            res = quality_gate._check_lane_targets()
        if is_ci:
            assert res.declaration_missing is not None
        else:
            assert res.declaration_missing is None
            assert res.warning is not None


class TestEmitLaneCheck:
    """The call-site mapping: fyi/warning → stderr (never stdout);
    declaration_missing → rc 1."""

    def test_warning_and_fyi_go_to_stderr_only(self, capsys: pytest.CaptureFixture[str]) -> None:
        res = quality_gate.LaneCheckResult(None, "WARN-TEXT", "FYI-TEXT")
        assert quality_gate._emit_lane_check(res) == 0
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "WARN-TEXT" in captured.err
        assert "FYI-TEXT" in captured.err

    def test_declaration_missing_maps_to_failure(self, capsys: pytest.CaptureFixture[str]) -> None:
        res = quality_gate.LaneCheckResult("MISSING-TEXT", None, None)
        assert quality_gate._emit_lane_check(res) == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "MISSING-TEXT" in captured.err

    def test_skip_result_is_silent(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert quality_gate._emit_lane_check(quality_gate.LaneCheckResult(None, None, None)) == 0
        captured = capsys.readouterr()
        assert captured.out == "" and captured.err == ""


@pytest.fixture
def _lane_repo(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """QS-521: the gate's repository is a throwaway one with no settings (the `QS` names), and the process's
    project is forgotten before and after the test: the real resolver reads the project settings."""
    import task_names  # type: ignore[import-not-found]

    repo = tmp_path_factory.mktemp("lane-repo")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    monkeypatch.setattr(quality_gate, "REPO_ROOT", repo)
    monkeypatch.setattr(task_names, "_project", None)
    return repo


@pytest.mark.usefixtures("_lane_repo")
class TestResolveLaneIssue:
    """Branch → issue resolution, incl. the CI detached-HEAD fallback
    (review N-1: `git branch --show-current` is empty on a pull_request
    merge-ref checkout; `--branch "${{ github.head_ref }}"` fills in)."""

    def _patch_branch(self, branch: str):
        def fake_run(cmd, **kwargs):
            assert cmd == ["git", "branch", "--show-current"]
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{branch}\n", stderr="")

        return patch.object(quality_gate, "_run", side_effect=fake_run)

    def test_qs_branch_resolves(self) -> None:
        with self._patch_branch("QS_45"):
            assert _REAL_RESOLVE_LANE_ISSUE(None) == (45, "QS_45")

    def test_non_task_branch_resolves_to_none(self) -> None:
        with self._patch_branch("main"):
            assert _REAL_RESOLVE_LANE_ISSUE(None) is None

    def test_detached_head_in_ci_falls_back_to_branch_override(self) -> None:
        with self._patch_branch(""), patch.object(quality_gate, "_is_ci", return_value=True):
            assert _REAL_RESOLVE_LANE_ISSUE("QS_45") == (45, "QS_45")

    def test_detached_head_locally_ignores_override(self) -> None:
        with self._patch_branch(""), patch.object(quality_gate, "_is_ci", return_value=False):
            assert _REAL_RESOLVE_LANE_ISSUE("QS_45") is None

    def test_detached_head_in_ci_without_override_is_none(self) -> None:
        with self._patch_branch(""), patch.object(quality_gate, "_is_ci", return_value=True):
            assert _REAL_RESOLVE_LANE_ISSUE(None) is None


class TestLaneLabelCache:
    """The label marker-file cache: keyed on (issue, branch), 10-minute
    TTL, `_is_ci()` bypass, and ONLY complete declarations are cached (a
    backfill-then-re-run can never be re-failed by a stale cache)."""

    def _gh_run(self, labels: list[str], calls: list[list[str]]):
        def fake_run(cmd, **kwargs):
            calls.append(list(cmd))
            payload = json.dumps({"labels": [{"name": n} for n in labels]})
            return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr="")

        return patch.object(quality_gate, "_run", side_effect=fake_run)

    def test_complete_declaration_is_cached_and_reused(self, tmp_path: Path) -> None:
        calls: list[list[str]] = []
        cache = tmp_path / ".lane_check_cache"
        with (
            patch.object(quality_gate, "LANE_CACHE_FILE", cache),
            patch.object(quality_gate, "_is_ci", return_value=False),
            self._gh_run(_LANE_FACTORY_TASK, calls),
        ):
            assert quality_gate._fetch_lane_labels(332, "QS_332") == _LANE_FACTORY_TASK
            assert quality_gate._fetch_lane_labels(332, "QS_332") == _LANE_FACTORY_TASK
        assert len(calls) == 1  # second hit served from the cache
        assert cache.exists()

    def test_incomplete_declaration_is_never_cached(self, tmp_path: Path) -> None:
        calls: list[list[str]] = []
        cache = tmp_path / ".lane_check_cache"
        with (
            patch.object(quality_gate, "LANE_CACHE_FILE", cache),
            patch.object(quality_gate, "_is_ci", return_value=False),
            self._gh_run(["bug"], calls),
        ):
            # The file cache, without the process's memo (QS-540), which keeps any answer.
            assert quality_gate._read_lane_labels(332, "QS_332") == ["bug"]
            assert quality_gate._read_lane_labels(332, "QS_332") == ["bug"]
        assert len(calls) == 2  # no cache write, no cache hit
        assert not cache.exists()

    def test_cache_is_keyed_on_issue_and_branch(self, tmp_path: Path) -> None:
        calls: list[list[str]] = []
        cache = tmp_path / ".lane_check_cache"
        with (
            patch.object(quality_gate, "LANE_CACHE_FILE", cache),
            patch.object(quality_gate, "_is_ci", return_value=False),
            self._gh_run(_LANE_FACTORY_TASK, calls),
        ):
            quality_gate._fetch_lane_labels(332, "QS_332")
            quality_gate._fetch_lane_labels(45, "QS_45")
        assert len(calls) == 2

    def test_expired_cache_refetches(self, tmp_path: Path) -> None:
        calls: list[list[str]] = []
        cache = tmp_path / ".lane_check_cache"
        cache.write_text(
            json.dumps(
                {
                    "issue": 332,
                    "branch": "QS_332",
                    "labels": _LANE_FACTORY_TASK,
                    "time": time.time() - quality_gate._LANE_CACHE_TTL_S - 1,
                }
            )
        )
        with (
            patch.object(quality_gate, "LANE_CACHE_FILE", cache),
            patch.object(quality_gate, "_is_ci", return_value=False),
            self._gh_run(_LANE_FACTORY_TASK, calls),
        ):
            quality_gate._fetch_lane_labels(332, "QS_332")
        assert len(calls) == 1

    def test_ci_bypasses_the_cache(self, tmp_path: Path) -> None:
        calls: list[list[str]] = []
        cache = tmp_path / ".lane_check_cache"
        cache.write_text(
            json.dumps(
                {
                    "issue": 332,
                    "branch": "QS_332",
                    "labels": _LANE_PRODUCT_TASK,
                    "time": time.time(),
                }
            )
        )
        with (
            patch.object(quality_gate, "LANE_CACHE_FILE", cache),
            patch.object(quality_gate, "_is_ci", return_value=True),
            self._gh_run(_LANE_FACTORY_TASK, calls),
        ):
            assert quality_gate._fetch_lane_labels(332, "QS_332") == _LANE_FACTORY_TASK
        assert len(calls) == 1

    def test_gh_failure_returns_none(self, tmp_path: Path) -> None:
        def failing_run(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom")

        with (
            patch.object(quality_gate, "LANE_CACHE_FILE", tmp_path / "c"),
            patch.object(quality_gate, "_is_ci", return_value=False),
            patch.object(quality_gate, "_run", side_effect=failing_run),
        ):
            assert quality_gate._fetch_lane_labels(332, "QS_332") is None


class TestLaneCheckImpactedCallSite:
    """Call site 1 (review CR-2 / planner N-3): inside `check_impacted()`,
    after `_ensure_testmon_db_safe()` and BEFORE the warm-baseline
    early-exit block — the hook must run on a pure-docs change set."""

    @pytest.fixture(autouse=True)
    def _testmon_db_present(self, tmp_path_factory: pytest.TempPathFactory):
        root = tmp_path_factory.mktemp("tmdb-lane")
        db = root / ".testmondata"
        _testmon_db(db)
        with (
            patch.object(quality_gate, "TESTMON_DATA", db),
            patch.object(quality_gate, "COVERAGE_DATA", root / ".coverage"),
        ):
            yield

    def _base_patches(self) -> contextlib.ExitStack:
        stack = contextlib.ExitStack()
        stack.enter_context(patch.object(quality_gate, "_impacted_tooling_available", return_value=True))
        stack.enter_context(patch.object(quality_gate, "_clean_orphan_cov_shards"))
        stack.enter_context(patch.object(quality_gate, "_ensure_testmon_db_safe"))
        return stack

    def test_pure_docs_crossing_warns_but_early_exit_still_passes(self, capsys: pytest.CaptureFixture[str]) -> None:
        """A cross-target pure-docs diff WARNS (exit code unaffected) even
        though the non-`.py` early exit then fires — the lane check runs
        before the warm-baseline block."""
        with (
            self._base_patches(),
            _patch_early_exit(["docs/agents/concepts/solver.md"]),
            _patch_lane_files(["docs/agents/concepts/solver.md"]),  # product-classified
            _patch_lane_issue(),
            _patch_lane_labels(_LANE_FACTORY_TASK),
        ):
            assert quality_gate.check_impacted() == 0
        err = capsys.readouterr().err
        assert "docs/agents/concepts/solver.md" in err
        assert "no Python files changed" in err  # the early exit still fired

    def test_untracked_scratch_file_never_warns(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Review-fix #01: the lane classification runs on the TRACKED
        change set only — an untracked local scratch file under a product
        prefix (present in `_impacted_early_exit_paths`'s union, which
        keeps it for the early-exit decision) must not earn the loud
        cross-target banner that CI would not print for the same tree."""
        with (
            self._base_patches(),
            _patch_early_exit(["docs/workflow/x.md", "custom_components/quiet_solar/scratch.py"]),
            _patch_lane_files(["docs/workflow/x.md"]),  # tracked only
            _patch_lane_issue(),
            _patch_lane_labels(_LANE_FACTORY_TASK),
            patch.object(quality_gate, "_resolve_diff_base", return_value=None),
        ):
            assert quality_gate.check_impacted() == 0
        err = capsys.readouterr().err
        assert "LANE WARNING" not in err

    def test_pure_docs_missing_declaration_fails(self) -> None:
        """A missing declaration FAILS even on a pure-docs change set."""
        with (
            self._base_patches(),
            _patch_early_exit(["docs/workflow/x.md"]),
            _patch_lane_files(["docs/workflow/x.md"]),
            _patch_lane_issue(),
            _patch_lane_labels([]),
        ):
            assert quality_gate.check_impacted() == 1

    def test_git_failure_locally_warns_and_pipeline_continues(self, capsys: pytest.CaptureFixture[str]) -> None:
        with (
            self._base_patches(),
            _patch_early_exit(None),
            _patch_lane_files(None),
            _patch_lane_issue(),
            _patch_lane_labels(_LANE_FACTORY_TASK),
            patch.object(quality_gate, "_resolve_diff_base", return_value=None),
            patch.object(quality_gate, "_is_ci", return_value=False),
        ):
            assert quality_gate.check_impacted() == 0
        assert "lane check" in capsys.readouterr().err

    def test_git_failure_in_ci_fails_closed(self) -> None:
        with (
            self._base_patches(),
            _patch_early_exit(None),
            _patch_lane_files(None),
            _patch_lane_issue(),
            _patch_lane_labels(_LANE_FACTORY_TASK),
            patch.object(quality_gate, "_is_ci", return_value=True),
        ):
            assert quality_gate.check_impacted() == 1

    def test_no_issue_resolvable_skips_and_pipeline_runs(self) -> None:
        """Not a task branch → the check silently skips (most fixtures)."""
        with (
            self._base_patches(),
            _patch_early_exit(["docs/x.md"]),
        ):
            # autouse fixture already stubs _resolve_lane_issue → None
            assert quality_gate.check_impacted() == 0


class TestLaneCheckSubcommand:
    """`--lane-check` (reviews CR-3 + N-1): a cheap subcommand running the
    lane steps only — no pytest, no coverage — in the execution-mode
    mutex ladder, short-circuiting before scope detection."""

    @pytest.mark.parametrize(
        "conflict",
        ["--impacted", "--quick", "--seed-testmon", "--adopt-testmon"],
    )
    def test_mutex_ladder_membership(self, conflict: str) -> None:
        argv = ["quality_gate.py", "--lane-check", conflict]
        if conflict in ("--quick", "--adopt-testmon"):
            argv.append("tests/qs")
        with patch("sys.argv", argv), pytest.raises(SystemExit) as exc_info:
            quality_gate.main()
        assert exc_info.value.code == 2

    def test_branch_flag_requires_lane_check(self) -> None:
        with (
            patch("sys.argv", ["quality_gate.py", "--branch", "QS_45"]),
            pytest.raises(SystemExit) as exc_info,
        ):
            quality_gate.main()
        assert exc_info.value.code == 2

    def test_forwards_branch_override_and_runs_no_gates(self) -> None:
        with (
            patch("sys.argv", ["quality_gate.py", "--lane-check", "--branch", "QS_45"]),
            patch.object(
                quality_gate,
                "_check_lane_targets",
                return_value=quality_gate.LaneCheckResult(None, None, None),
            ) as lane_mock,
            patch.object(quality_gate, "full_run") as full_run,
            patch.object(quality_gate, "check_impacted") as impacted,
            pytest.raises(SystemExit) as exc_info,
        ):
            quality_gate.main()
        assert exc_info.value.code == 0
        lane_mock.assert_called_once_with("QS_45")
        full_run.assert_not_called()
        impacted.assert_not_called()

    def test_git_failure_in_ci_fails_closed_end_to_end(self) -> None:
        """The change set is fail-closed: a git failure (`None`) in CI exits
        non-zero from the subcommand."""
        with (
            patch("sys.argv", ["quality_gate.py", "--lane-check"]),
            _patch_lane_files(None),
            _patch_lane_issue(),
            _patch_lane_labels(_LANE_FACTORY_TASK),
            patch.object(quality_gate, "_is_ci", return_value=True),
            pytest.raises(SystemExit) as exc_info,
        ):
            quality_gate.main()
        assert exc_info.value.code == 1

    def test_warning_lands_in_github_step_summary(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        summary = tmp_path / "summary.md"
        monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
        with (
            patch("sys.argv", ["quality_gate.py", "--lane-check"]),
            _patch_lane_files(["custom_components/quiet_solar/a.py"]),
            _patch_lane_issue(),
            _patch_lane_labels(_LANE_FACTORY_TASK),
            pytest.raises(SystemExit) as exc_info,
        ):
            quality_gate.main()
        assert exc_info.value.code == 0  # a crossing never fails
        assert "custom_components/quiet_solar/a.py" in summary.read_text(encoding="utf-8")

    def test_missing_declaration_exits_nonzero(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
        with (
            patch("sys.argv", ["quality_gate.py", "--lane-check"]),
            _patch_lane_files(["scripts/x.sh"]),
            _patch_lane_issue(),
            _patch_lane_labels([]),
            pytest.raises(SystemExit) as exc_info,
        ):
            quality_gate.main()
        assert exc_info.value.code == 1


@pytest.mark.usefixtures("_lane_repo")
class TestResolveLaneIssueUnderscore:
    """Review-fix #01: `int()` accepts underscore digit-grouping, so a
    branch `QS_332_2` parsed as issue #3322 and the gate enforced the
    wrong issue's declaration."""

    def _patch_branch(self, branch: str):
        def fake_run(cmd, **kwargs):
            assert cmd == ["git", "branch", "--show-current"]
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{branch}\n", stderr="")

        return patch.object(quality_gate, "_run", side_effect=fake_run)

    @pytest.mark.parametrize("branch", ["QS_332_2", "QS_1_000", "QS_", "QS_x2"])
    def test_non_pure_digit_suffix_resolves_to_none(self, branch: str) -> None:
        with self._patch_branch(branch):
            assert _REAL_RESOLVE_LANE_ISSUE(None) is None

    def test_ci_override_with_underscore_grouping_is_rejected_too(self) -> None:
        with self._patch_branch(""), patch.object(quality_gate, "_is_ci", return_value=True):
            assert _REAL_RESOLVE_LANE_ISSUE("QS_332_2") is None


class TestFetchLaneLabelsTimeout:
    """Review-fix #01: the `gh issue view` call sits on the `--impacted`
    pre-commit hot path — it must carry a bounded timeout (a half-dead
    network with a cold cache must not hang the sub-15s gate). rc 124
    maps to the existing `!= 0 → None → local warn+skip` path."""

    def test_gh_call_carries_a_bounded_timeout(self, tmp_path: Path) -> None:
        seen_timeouts: list[float | None] = []

        def fake_run(cmd, timeout=None, **kwargs):
            seen_timeouts.append(timeout)
            payload = json.dumps({"labels": [{"name": n} for n in _LANE_FACTORY_TASK]})
            return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr="")

        with (
            patch.object(quality_gate, "LANE_CACHE_FILE", tmp_path / "c"),
            patch.object(quality_gate, "_is_ci", return_value=False),
            patch.object(quality_gate, "_run", side_effect=fake_run),
        ):
            quality_gate._fetch_lane_labels(332, "QS_332")
        assert len(seen_timeouts) == 1
        assert seen_timeouts[0] is not None and seen_timeouts[0] > 0

    def test_timeout_rc_124_degrades_to_none(self, tmp_path: Path) -> None:
        def fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 124, stdout="", stderr="timed out")

        with (
            patch.object(quality_gate, "LANE_CACHE_FILE", tmp_path / "c"),
            patch.object(quality_gate, "_is_ci", return_value=False),
            patch.object(quality_gate, "_run", side_effect=fake_run),
        ):
            assert quality_gate._fetch_lane_labels(332, "QS_332") is None


class TestSeedModeSkipsLaneCheck:
    """Review-fix #01: AC-5's "never runs in --seed-testmon" clause was
    unpinned (only the `--quick` half had a dedicated skip test)."""

    def test_seed_testmon_never_runs_the_lane_check(self) -> None:
        with (
            patch("sys.argv", ["quality_gate.py", "--seed-testmon"]),
            patch.object(quality_gate, "_check_lane_targets") as lane_mock,
            patch.object(quality_gate, "seed_testmon", return_value=0),
            pytest.raises(SystemExit) as exc_info,
        ):
            quality_gate.main()
        assert exc_info.value.code == 0
        lane_mock.assert_not_called()


class TestFetchLaneLabelsNullLabels:
    """Review-fix #03: `"labels": null` is a valid-JSON response the API
    can return. With a bare `.get("labels", [])` the comprehension raised
    `TypeError`, was swallowed by the broad `except`, and degraded to
    `None` — i.e. the gh-FAILURE path (local warn+skip / CI fail closed)
    for a response that was perfectly readable. The honest answer is an
    empty label list, which then fails the declaration check on its own
    merits."""

    def test_null_labels_resolve_to_an_empty_list(self, tmp_path: Path) -> None:
        def fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"labels": None}), stderr="")

        with (
            patch.object(quality_gate, "LANE_CACHE_FILE", tmp_path / "c"),
            patch.object(quality_gate, "_is_ci", return_value=False),
            patch.object(quality_gate, "_run", side_effect=fake_run),
        ):
            assert quality_gate._fetch_lane_labels(332, "QS_332") == []

    def test_null_labels_fail_the_declaration_rather_than_the_fetch(self, tmp_path: Path) -> None:
        """End-to-end: the result is a declaration FAILURE (actionable),
        not a `gh`-unavailable warn+skip (silent locally)."""

        def fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"labels": None}), stderr="")

        with (
            patch.object(quality_gate, "LANE_CACHE_FILE", tmp_path / "c"),
            patch.object(quality_gate, "_is_ci", return_value=False),
            patch.object(quality_gate, "_run", side_effect=fake_run),
            _patch_lane_issue(),
            _patch_lane_files(["scripts/qs/x.py"]),
        ):
            res = quality_gate._check_lane_targets()
        assert res.declaration_missing is not None
        assert "gh issue edit 332" in res.declaration_missing

    def test_malformed_label_entries_degrade_to_none(self, tmp_path: Path) -> None:
        """A malformed ENTRY (null / no `name`) is genuinely unreadable —
        it keeps the existing unavailable semantics, unlike a null field."""

        def fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"labels": [{"id": 1}]}), stderr="")

        with (
            patch.object(quality_gate, "LANE_CACHE_FILE", tmp_path / "c"),
            patch.object(quality_gate, "_is_ci", return_value=False),
            patch.object(quality_gate, "_run", side_effect=fake_run),
        ):
            assert quality_gate._fetch_lane_labels(332, "QS_332") is None


class TestFetchLaneLabelsNonDictJson:
    """Review-fix #04: a non-dict top-level JSON value (`null`, `[]`, `42`)
    made `data.get(...)` raise `AttributeError`, which was not in the
    except tuple — it escaped as a raw traceback instead of the `None`
    (gh-unavailable) degrade path."""

    @pytest.mark.parametrize("raw", ["null", "[]", "42"])
    def test_non_dict_json_degrades_to_none(self, tmp_path: Path, raw: str) -> None:
        def fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 0, stdout=raw, stderr="")

        with (
            patch.object(quality_gate, "LANE_CACHE_FILE", tmp_path / "c"),
            patch.object(quality_gate, "_is_ci", return_value=False),
            patch.object(quality_gate, "_run", side_effect=fake_run),
        ):
            assert quality_gate._fetch_lane_labels(332, "QS_332") is None


# --- The dumb path: `--ci <job>` and the no-argument full run ---


class _Steps:
    """Stands in for `quality_gate._step`: records each command, returns a scripted exit code."""

    def __init__(self, codes: dict[str, int] | None = None) -> None:
        self.codes = codes or {}
        self.calls: list[tuple[str, list[str], dict[str, str] | None]] = []

    def __call__(self, name: str, cmd: list[str], env: dict[str, str] | None = None) -> int:
        self.calls.append((name, cmd, env))
        return self.codes.get(name, 0)

    @property
    def names(self) -> list[str]:
        return [name for name, _, _ in self.calls]

    def cmd(self, name: str) -> list[str]:
        return next(cmd for step, cmd, _ in self.calls if step == name)

    def env(self, name: str) -> dict[str, str]:
        env = next(env for step, _, env in self.calls if step == name)
        assert env is not None
        return env


class TestStep:
    """`_step` runs a real command and hands back its real exit code."""

    def test_exit_code_and_output_pass_through(self, capfd: pytest.CaptureFixture[str]) -> None:
        rc = quality_gate._step("demo", [sys.executable, "-c", "import sys; print('hello'); sys.exit(3)"])
        assert rc == 3
        out = capfd.readouterr().out
        assert "hello" in out
        assert "[demo] FAIL (exit 3)" in out

    def test_missing_executable_is_127(self, capfd: pytest.CaptureFixture[str]) -> None:
        assert quality_gate._step("demo", ["/nonexistent/tool"]) == 127
        capfd.readouterr()

    def test_runs_from_the_repo_root(self, capfd: pytest.CaptureFixture[str]) -> None:
        quality_gate._step("demo", [sys.executable, "-c", "import os; print(os.getcwd())"])
        assert str(quality_gate.REPO_ROOT) in capfd.readouterr().out


class TestCiJobs:
    def test_lint_covers_product_and_harness_and_runs_both_commands(self) -> None:
        steps = _Steps({"ruff_lint": 1})
        with patch.object(quality_gate, "_step", steps):
            assert quality_gate.ci_lint() == 1
        assert steps.names == ["ruff_lint", "ruff_format"]
        for name, args in (("ruff_lint", ["check"]), ("ruff_format", ["format", "--check"])):
            cmd = steps.cmd(name)
            assert cmd[:3] == [quality_gate.VENV_PYTHON, "-m", "ruff"]
            assert cmd[3:] == [
                *args,
                "custom_components/quiet_solar/",
                "scripts/",
                "tests/qs/",
                "tests/test_quality_gate.py",
            ]

    def test_lint_passes_when_both_pass(self) -> None:
        with patch.object(quality_gate, "_step", _Steps()):
            assert quality_gate.ci_lint() == 0

    def test_lint_fails_on_format_alone(self) -> None:
        with patch.object(quality_gate, "_step", _Steps({"ruff_format": 1})):
            assert quality_gate.ci_lint() == 1

    def test_typecheck_is_mypy_on_the_lint_targets(self) -> None:
        steps = _Steps({"mypy": 2})
        with patch.object(quality_gate, "_step", steps):
            assert quality_gate.ci_typecheck() == 2
        assert steps.cmd("mypy") == [
            quality_gate.VENV_PYTHON,
            "-m",
            "mypy",
            "custom_components/quiet_solar/",
            "scripts/",
            "tests/qs/",
            "tests/test_quality_gate.py",
        ]

    def test_every_factory_python_file_is_a_lint_target(self) -> None:
        """QS-483 D7: no factory Python file escapes ruff and mypy, and every
        `LINT_TARGETS` entry names tracked Python files (a missing path, or a
        directory with no `.py`, would make the tools fail)."""
        # `-z`: a non-ASCII path is not C-quoted (and so not dropped by `classify`).
        out = subprocess.run(
            ["git", "ls-files", "-z", "--", "*.py", "*.pyi"],
            cwd=quality_gate.REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        listed = [f for f in out.split("\0") if f]
        assert listed
        unchecked = [f for f in listed if targets.classify(f) == "factory" and not quality_gate._in_lint_targets(f)]
        assert unchecked == []
        for entry in quality_gate.LINT_TARGETS:
            if entry.endswith("/"):
                assert any(f.startswith(entry) for f in listed), entry
            else:
                assert entry in listed, entry

    def test_impacted_and_ci_run_the_same_lint_and_type_commands(self) -> None:
        """One command per tool: what passes before the commit is what CI runs."""
        steps = _Steps()
        captured: list[list[str]] = []

        def fake_run(cmd: list[str], *_a: Any, **_k: Any) -> subprocess.CompletedProcess[str]:
            captured.append(cmd)
            return _cp(0)

        with patch.object(quality_gate, "_step", steps), patch.object(quality_gate, "_run", side_effect=fake_run):
            quality_gate.ci_lint()
            quality_gate.ci_typecheck()
            quality_gate.check_ruff_lint()
            quality_gate.check_ruff_format()
            quality_gate.check_mypy()
        assert captured == [steps.cmd("ruff_lint"), steps.cmd("ruff_format"), steps.cmd("mypy")]

    def test_shard_command_and_environment(self, tmp_path: Path) -> None:
        steps = _Steps({"shard 2/4": 1})
        with (
            patch.object(quality_gate, "_step", steps),
            patch.object(quality_gate, "_record_collected_total") as collect,
        ):
            assert quality_gate.ci_shard(2, tmp_path / "out") == 1
        collect.assert_not_called()
        cmd = steps.cmd("shard 2/4")
        assert cmd[:4] == [quality_gate.VENV_PYTHON, "-m", "pytest", "tests/"]
        assert cmd[cmd.index("-n") + 1] == "auto"
        assert cmd[cmd.index("--splits") + 1] == str(quality_gate.CI_SPLITS)
        assert cmd[cmd.index("--group") + 1] == "2"
        assert "--cov=custom_components/quiet_solar" in cmd
        assert f"--junitxml={tmp_path / 'out' / 'junit-shard-2.xml'}" in cmd
        env = steps.env("shard 2/4")
        assert env["TZ"] == "Europe/Paris"
        assert env["COVERAGE_CORE"] == "sysmon"
        assert (tmp_path / "out").is_dir()

    def test_shard_coverage_data_is_written_at_the_root_then_moved(self, tmp_path: Path) -> None:
        """A nested `pytest --cov` run by a test inherits `COVERAGE_FILE`: a relative
        name keeps it away from the shard's data, wherever the artifacts go."""
        root = tmp_path / "repo"
        root.mkdir()
        out = tmp_path / "out"
        seen: dict[str, str] = {}

        def fake_step(name: str, cmd: list[str], env: dict[str, str] | None = None) -> int:
            assert env is not None
            seen["COVERAGE_FILE"] = env["COVERAGE_FILE"]
            # What pytest-cov leaves at the repo root: the data file, and a worker's stray one.
            (root / ".coverage.shard-3").write_text("data")
            (root / ".coverage.shard-3.host.42.XyZ").write_text("stray")
            (root / ".coverage").write_text("the repo's own")
            return 0

        with patch.object(quality_gate, "REPO_ROOT", root), patch.object(quality_gate, "_step", fake_step):
            assert quality_gate.ci_shard(3, out) == 0
        assert seen["COVERAGE_FILE"] == ".coverage.shard-3"
        assert sorted(p.name for p in out.iterdir()) == [".coverage.shard-3", ".coverage.shard-3.host.42.XyZ"]
        assert sorted(p.name for p in root.iterdir()) == [".coverage"]

    def test_shard_coverage_data_stays_when_the_artifacts_are_the_repo_root(self, tmp_path: Path) -> None:
        """CI's layout: the upload step picks the files up where pytest left them."""

        def fake_step(name: str, cmd: list[str], env: dict[str, str] | None = None) -> int:
            (tmp_path / ".coverage.shard-2").write_text("data")
            return 0

        with patch.object(quality_gate, "REPO_ROOT", tmp_path), patch.object(quality_gate, "_step", fake_step):
            assert quality_gate.ci_shard(2, tmp_path) == 0
        assert (tmp_path / ".coverage.shard-2").read_text() == "data"

    @pytest.mark.parametrize(
        ("summary", "expected"),
        [("40 tests collected in 1.2s", "40"), ("12/40 tests collected (28 deselected) in 1.2s", "12")],
        ids=["plain", "deselected"],
    )
    def test_shard_1_records_the_collected_total(self, tmp_path: Path, summary: str, expected: str) -> None:
        steps = _Steps()
        collected = subprocess.CompletedProcess([], 0, stdout=f"tests/test_a.py::test_x\n\n{summary}\n", stderr="")
        with (
            patch.object(quality_gate, "_step", steps),
            patch.object(quality_gate.subprocess, "run", return_value=collected) as run,
        ):
            assert quality_gate.ci_shard(1, tmp_path) == 0
        assert (tmp_path / "total-collected.txt").read_text().strip() == expected
        assert "--collect-only" in run.call_args.args[0]
        assert run.call_args.kwargs["env"]["TZ"] == "Europe/Paris"
        assert steps.names == ["shard 1/4"]

    @pytest.mark.parametrize(
        ("returncode", "stdout", "expected"),
        [(2, "ERROR collecting tests/test_a.py\n", 2), (0, "nothing useful\n", 1)],
        ids=["collection-error", "no-summary"],
    )
    def test_shard_1_fails_without_running_when_the_count_is_unknown(
        self, tmp_path: Path, returncode: int, stdout: str, expected: int
    ) -> None:
        steps = _Steps()
        collected = subprocess.CompletedProcess([], returncode, stdout=stdout, stderr="")
        with (
            patch.object(quality_gate, "_step", steps),
            patch.object(quality_gate.subprocess, "run", return_value=collected),
        ):
            assert quality_gate.ci_shard(1, tmp_path) == expected
        assert steps.calls == []
        assert not (tmp_path / "total-collected.txt").exists()

    def test_aggregate_runs_every_check_in_order(self, tmp_path: Path) -> None:
        steps = _Steps()
        with (
            patch.object(quality_gate, "_step", steps),
            patch.object(quality_gate, "check_translations", return_value={"name": "translations", "passed": True}),
        ):
            assert quality_gate.ci_aggregate(tmp_path) == 0
        assert steps.names == ["reconcile", "coverage combine", "coverage report"]
        reconcile = steps.cmd("reconcile")
        assert reconcile[1] == str(quality_gate.SCRIPT_DIR / "ci_reconcile_shards.py")
        assert reconcile[2:] == [str(tmp_path), "--splits", str(quality_gate.CI_SPLITS)]
        assert steps.cmd("coverage combine")[1:] == ["-m", "coverage", "combine", str(tmp_path)]
        assert steps.cmd("coverage report")[1:] == ["-m", "coverage", "report", "--show-missing", "--fail-under=100"]
        # The combined data stays beside the shards, away from the repo's own `.coverage`.
        for name in ("coverage combine", "coverage report"):
            assert steps.env(name)["COVERAGE_FILE"] == str(tmp_path / ".coverage")

    @pytest.mark.parametrize(
        ("codes", "translations_pass", "expected_rc", "expected_steps"),
        [
            ({}, False, 1, ["reconcile", "coverage combine", "coverage report"]),
            ({"reconcile": 1}, True, 1, ["reconcile", "coverage combine", "coverage report"]),
            ({"coverage report": 2}, True, 2, ["reconcile", "coverage combine", "coverage report"]),
            ({"coverage combine": 1}, True, 1, ["reconcile", "coverage combine"]),
        ],
        ids=["translations-stale", "shards-do-not-reconcile", "coverage-below-100", "nothing-to-combine"],
    )
    def test_aggregate_fails_when_any_check_fails(
        self,
        tmp_path: Path,
        codes: dict[str, int],
        translations_pass: bool,
        expected_rc: int,
        expected_steps: list[str],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        steps = _Steps(codes)
        translations = {"name": "translations", "passed": translations_pass, "detail": "en.json was outdated"}
        with (
            patch.object(quality_gate, "_step", steps),
            patch.object(quality_gate, "check_translations", return_value=translations),
        ):
            assert quality_gate.ci_aggregate(tmp_path) == expected_rc
        assert steps.names == expected_steps
        assert ("en.json was outdated" in capsys.readouterr().out) is (not translations_pass)

    def test_doc_drift_checks_the_tracked_change_set(self) -> None:
        steps = _Steps({"doc-drift": 1})
        with (
            patch.object(quality_gate, "_step", steps),
            patch.object(quality_gate, "_change_set", return_value=["a.py", "docs/b.md"]) as change_set,
        ):
            assert quality_gate.ci_doc_drift("QS_12") == 1
        change_set.assert_called_once_with(untracked=False)
        cmd = steps.cmd("doc-drift")
        assert cmd[1] == str(quality_gate.SCRIPT_DIR / "check_doc_drift.py")
        assert cmd[2:] == ["--branch", "QS_12", "--paths", "a.py", "docs/b.md"]

    def test_doc_drift_fails_closed_when_git_cannot_give_the_change_set(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        steps = _Steps()
        with patch.object(quality_gate, "_step", steps), patch.object(quality_gate, "_change_set", return_value=None):
            assert quality_gate.ci_doc_drift(None) == 1
        assert steps.calls == []
        assert "FAIL" in capsys.readouterr().out

    def test_doc_drift_passes_on_a_branch_with_no_task(self, capfd: pytest.CaptureFixture[str]) -> None:
        """A PR from a branch that is not `QS_<N>` has no story: the real checker still runs, and passes clean."""
        with patch.object(quality_gate, "_change_set", return_value=["scripts/qs/quality_gate.py", "README.md"]):
            assert quality_gate.ci_doc_drift("harness-simplification") == 0
        capfd.readouterr()


class TestFullRun:
    def _run(self, **codes: int) -> tuple[int, list[str]]:
        ran: list[str] = []

        def check(name: str):  # type: ignore[no-untyped-def]
            def _fn() -> int:
                ran.append(name)
                return codes.get(name, 0)

            return _fn

        with (
            patch.object(quality_gate, "ci_lint", check("lint")),
            patch.object(quality_gate, "ci_typecheck", check("typecheck")),
            patch.object(quality_gate, "ci_translations", check("translations")),
            patch.object(quality_gate, "full_suite", check("tests")),
            patch.object(quality_gate, "ci_harness", check("harness")),
            patch.object(quality_gate, "_change_set", side_effect=AssertionError("the full run reads no change set")),
            patch.object(quality_gate, "_run", side_effect=AssertionError("the full run captures nothing")),
        ):
            return quality_gate.full_run(), ran

    def test_everything_runs_and_passes(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert self._run() == (0, ["lint", "typecheck", "translations", "tests", "harness"])
        assert "All quality gates passed." in capsys.readouterr().out

    def test_a_failure_does_not_stop_the_later_checks(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc, ran = self._run(lint=1, tests=5, harness=1)
        assert rc == 1
        assert ran == ["lint", "typecheck", "translations", "tests", "harness"]
        assert "FAILED gates: lint, tests, harness" in capsys.readouterr().out

    def test_exit_code_is_the_failing_checks_own(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert self._run(tests=5)[0] == 5
        capsys.readouterr()

    def test_the_suite_runs_whole_in_parallel_at_100_percent(self) -> None:
        steps = _Steps()
        with patch.object(quality_gate, "_step", steps):
            assert quality_gate.full_suite() == 0
        cmd = steps.cmd("tests")
        assert cmd[:4] == [quality_gate.VENV_PYTHON, "-m", "pytest", "tests/"]
        assert cmd[cmd.index("-n") + 1] == "auto"
        assert "--cov=custom_components/quiet_solar" in cmd
        assert "--cov-fail-under=100" in cmd
        assert "--testmon" not in cmd
        env = steps.env("tests")
        assert env["TZ"] == "Europe/Paris"
        assert env["COVERAGE_CORE"] == "sysmon"

    def test_translations_check_reports_its_reason(self, capsys: pytest.CaptureFixture[str]) -> None:
        stale = {"name": "translations", "passed": False, "detail": "en.json was outdated", "stderr": "boom"}
        with patch.object(quality_gate, "check_translations", return_value=stale):
            assert quality_gate.ci_translations() == 1
        out = capsys.readouterr().out
        assert "en.json was outdated" in out
        assert "boom" in out


class TestCiCli:
    @staticmethod
    def _main(*argv: str) -> int:
        with patch("sys.argv", ["quality_gate.py", *argv]), pytest.raises(SystemExit) as exc:
            quality_gate.main()
        code = exc.value.code
        assert isinstance(code, int)
        return code

    def test_no_argument_is_the_full_run(self) -> None:
        with patch.object(quality_gate, "full_run", return_value=7) as full:
            assert self._main() == 7
        full.assert_called_once_with()

    @pytest.mark.parametrize(
        ("job", "function"),
        [("lint", "ci_lint"), ("typecheck", "ci_typecheck")],
    )
    def test_jobs_without_arguments(self, job: str, function: str) -> None:
        with patch.object(quality_gate, function, return_value=4) as fn, patch.object(quality_gate, "full_run") as full:
            assert self._main("--ci", job) == 4
        fn.assert_called_once_with()
        full.assert_not_called()

    def test_shard_and_aggregate_take_the_artifacts_directory(self, tmp_path: Path) -> None:
        with patch.object(quality_gate, "ci_shard", return_value=0) as shard:
            assert self._main("--ci", "shard", "--shard", "3", "--artifacts", str(tmp_path)) == 0
        shard.assert_called_once_with(3, tmp_path.resolve())
        with patch.object(quality_gate, "ci_aggregate", return_value=0) as aggregate:
            assert self._main("--ci", "aggregate", "--artifacts", str(tmp_path)) == 0
        aggregate.assert_called_once_with(tmp_path.resolve())

    def test_artifacts_default_to_the_repo_root(self) -> None:
        with patch.object(quality_gate, "ci_shard", return_value=0) as shard:
            assert self._main("--ci", "shard", "--shard", "1") == 0
        shard.assert_called_once_with(1, quality_gate.REPO_ROOT)

    def test_doc_drift_takes_the_branch(self) -> None:
        with patch.object(quality_gate, "ci_doc_drift", return_value=0) as drift:
            assert self._main("--ci", "doc-drift", "--branch", "QS_12") == 0
        drift.assert_called_once_with("QS_12")

    @pytest.mark.parametrize(
        "argv",
        [
            ["--ci", "shard"],
            ["--ci", "shard", "--shard", "0"],
            ["--ci", "shard", "--shard", "5"],
            ["--ci", "lint", "--shard", "1"],
            ["--ci", "lint", "--artifacts", "x"],
            ["--ci", "lint", "--branch", "QS_1"],
            ["--ci", "nope"],
            ["--ci", "lint", "--impacted"],
            ["--ci", "lint", "--quick", "tests/qs"],
            ["--ci", "lint", "--lane-check"],
            ["--ci", "lint", "--seed-testmon"],
            ["--shard", "1"],
            ["--artifacts", "x"],
        ],
        ids=lambda argv: " ".join(argv),
    )
    def test_usage_errors_exit_2(self, argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
        with patch.object(quality_gate, "full_run") as full, patch.object(quality_gate, "run_ci_job") as job:
            assert self._main(*argv) == 2
        full.assert_not_called()
        job.assert_not_called()
        capsys.readouterr()

    def test_tools_run_under_the_launching_interpreter_where_there_is_no_venv(self, tmp_path: Path) -> None:
        """A CI runner has no `venv/`: the tools are the ones installed for the interpreter running the gate."""
        scripts = tmp_path / "scripts" / "qs"
        scripts.mkdir(parents=True)
        for name in ("quality_gate.py", "targets.py"):
            shutil.copy2(SCRIPTS_DIR / name, scripts / name)
        probe = (
            f"import sys; sys.path.insert(0, {str(scripts)!r}); import quality_gate; print(quality_gate.VENV_PYTHON)"
        )
        result = subprocess.run([sys.executable, "-S", "-c", probe], capture_output=True, text=True, check=True)
        assert result.stdout.strip() == sys.executable
        assert Path(quality_gate.VENV_PYTHON).name.startswith("python")

    def test_the_gate_loads_on_a_bare_interpreter(self) -> None:
        """Two CI jobs run it with nothing installed: `-S` hides every third-party package."""
        result = subprocess.run(
            [sys.executable, "-S", str(SCRIPTS_DIR / "quality_gate.py"), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert "--ci" in result.stdout


# --- What `--impacted` runs beside the testmon pass ---


class TestImpactedExtraTests:
    """What `--impacted` runs outright besides the harness run (QS-547: `tests/qs` and its guards left)."""

    GATE = "tests/test_quality_gate.py"
    UI = "tests/test_dashboard_rendering.py"
    TRACES = "tests/qs/test_project_traces_project.py"

    @pytest.mark.parametrize(
        ("paths", "selection", "expected"),
        [
            (["scripts/qs/agent_templates/qs-implement-task.md.j2"], "all", []),
            ([".claude/commands/implement-task.md"], "all", []),
            (["docs/agents/concepts/charger-budgeting.md"], "all", []),
            ([".qs/traces-baseline.json"], "all", []),
            (["scripts/qs/quality_gate.py"], [], [TRACES, "tests/test_quality_gate.py"]),
            (["tests/test_quality_gate.py"], None, ["tests/test_quality_gate.py"]),
            (["scripts/qs/targets.py"], [], [TRACES, "tests/test_quality_gate.py"]),
            (["scripts/qs/check_doc_drift.py"], [], [TRACES, "tests/test_quality_gate.py"]),
            (["scripts/qs/task_base.py"], [], [TRACES, "tests/test_quality_gate.py"]),
            # A harness script's or test's lines are read as text by the ratchet (<prefix>-545 D10, QS-547 D19).
            (["scripts/qs/review_ledger.py"], [], [TRACES]),
            (["scripts/qs/launchers/claude.py"], ["tests/qs/test_task_names.py"], [TRACES]),
            (["tests/qs/test_targets.py"], [], [TRACES]),
            (
                ["tests/qs/launchers/test_claude.py", "tests/test_quality_gate.py"],
                [],
                [TRACES, "tests/test_quality_gate.py"],
            ),
            # The whole of tests/qs runs: the ratchet test with it.
            (["scripts/qs/what_next.py", "scripts/worktree-setup.sh"], "all", []),
            (["scripts/qs/quality_gate.py"], "all", ["tests/test_quality_gate.py"]),
            (["custom_components/quiet_solar/ui/quiet_solar_dashboard_template.yaml.j2"], None, [UI]),
            (["custom_components/quiet_solar/ui/resources/qs-car-card.js"], None, [UI]),
            # What testmon follows on its own, or what no test reads.
            (["scripts/generate_translations.py"], None, []),
            (["custom_components/quiet_solar/ui/dashboard.py"], None, []),
            (["custom_components/quiet_solar/home_model/load.py"], None, []),
            (["docs/stories/QS-12.story.md"], None, []),
            ([], None, []),
            (
                ["scripts/qs/quality_gate.py", "docs/workflow/overview.md", "custom_components/quiet_solar/ui/a.j2"],
                "all",
                ["tests/test_quality_gate.py", UI],
            ),
            (None, "all", ["tests/test_quality_gate.py", UI]),
        ],
        ids=lambda value: "+".join(value) if isinstance(value, list) and value else None,
    )
    def test_which_test_paths_a_change_set_calls_for(
        self, paths: list[str] | None, selection: Any, expected: list[str]
    ) -> None:
        """AC-5 (j): the pins stub `_harness_selection`, so they do not depend on the real tree."""
        stub = selection if selection is not None else AssertionError("no harness selection needed")
        with patch.object(quality_gate, "_harness_selection", side_effect=lambda _p: stub) as select:
            assert quality_gate._impacted_extra_test_paths(paths) == expected
        if selection is None:
            select.assert_not_called()

    def test_a_selection_passed_in_is_not_computed_again(self) -> None:
        with patch.object(quality_gate, "_harness_selection", side_effect=AssertionError("computed again")):
            assert quality_gate._impacted_extra_test_paths(["scripts/qs/utils.py"], []) == [self.TRACES]
            assert quality_gate._impacted_extra_test_paths(["scripts/qs/utils.py"], "all") == []

    def test_nothing_runs_when_nothing_is_called_for(self) -> None:
        with patch.object(quality_gate, "check_pytest_files") as run:
            assert _REAL_IMPACTED_EXTRA_TESTS(["custom_components/quiet_solar/const.py"]) == []
        run.assert_not_called()

    def test_the_paths_run_without_coverage_and_pass(self, capsys: pytest.CaptureFixture[str]) -> None:
        with patch.object(quality_gate, "check_pytest_files", return_value={"name": "pytest", "passed": True}) as run:
            assert _REAL_IMPACTED_EXTRA_TESTS(["docs/workflow/overview.md", "scripts/qs/quality_gate.py"]) == []
        run.assert_called_once_with(["tests/test_quality_gate.py"])
        assert "[extra-tests] PASS" in capsys.readouterr().err

    def test_a_failure_is_reported_with_the_command_to_rerun(self, capsys: pytest.CaptureFixture[str]) -> None:
        failed = {"name": "pytest", "passed": False, "detail": "FAILED tests/qs/test_x.py::test_y", "stderr": ""}
        with patch.object(quality_gate, "check_pytest_files", return_value=failed):
            assert _REAL_IMPACTED_EXTRA_TESTS(["scripts/qs/review_ledger.py"], []) == ["extra_tests"]
        err = capsys.readouterr().err
        assert "[extra-tests] FAILED tests/qs/test_x.py::test_y" in err
        assert f"quality_gate.py --quick {self.TRACES}" in err

    def test_the_ratchet_test_runs_in_a_harness_invocation(self) -> None:
        """AC-5 (j): `check_pytest_files` routes it to the harness side, with `--confcutdir=tests/qs`, no testmon."""
        cmds: list[list[str]] = []

        def stream(cmd: list[str], total_tests: int | None = None) -> dict:
            cmds.append(cmd)
            return {"name": "pytest", "passed": True, "returncode": 0, "detail": "", "stderr": ""}

        with (
            patch.object(quality_gate, "_collect_test_count", return_value=1),
            patch.object(quality_gate, "_stream_pytest", side_effect=stream),
        ):
            assert _REAL_IMPACTED_EXTRA_TESTS(["tests/qs/test_targets.py"], []) == []
        [cmd] = cmds
        assert str(quality_gate.REPO_ROOT / self.TRACES) in cmd
        assert _CONFCUT_HARNESS in cmd
        assert not [arg for arg in cmd if "testmon" in arg]


class TestImpactedDocDrift:
    def test_clean_change_set_passes(self, capsys: pytest.CaptureFixture[str]) -> None:
        with patch.object(quality_gate, "_run", return_value=_cp(0)) as run:
            assert _REAL_IMPACTED_DOC_DRIFT(["a.py"]) == []
        cmd = run.call_args.args[0]
        assert cmd[0] == quality_gate.VENV_PYTHON
        assert cmd[1:] == [str(quality_gate.SCRIPT_DIR / "check_doc_drift.py"), "--paths", "a.py"]
        assert "[doc-drift] PASS" in capsys.readouterr().err

    def test_a_stale_doc_fails_and_its_ways_out_are_printed(self, capsys: pytest.CaptureFixture[str]) -> None:
        checker = _cp(1, stdout="stale: docs/agents/x.md\n  either update docs/agents/x.md\n", stderr="")
        with patch.object(quality_gate, "_run", return_value=checker):
            assert _REAL_IMPACTED_DOC_DRIFT(["a.py"]) == ["doc_drift"]
        err = capsys.readouterr().err
        assert "[doc-drift] stale: docs/agents/x.md" in err
        assert "[doc-drift]   either update docs/agents/x.md" in err

    def test_unknown_change_set_skips(self, capsys: pytest.CaptureFixture[str]) -> None:
        with patch.object(quality_gate, "_run") as run:
            assert _REAL_IMPACTED_DOC_DRIFT(None) == []
        run.assert_not_called()
        assert "[doc-drift] SKIP" in capsys.readouterr().err

    def test_the_real_checker_judges_a_real_change_set(self, capsys: pytest.CaptureFixture[str]) -> None:
        """End to end against this repository's docs: a covered source alone is stale, with its doc it is not."""
        source = "custom_components/quiet_solar/ha_model/charger.py"
        doc = "docs/agents/concepts/charger-budgeting.md"
        assert _REAL_IMPACTED_DOC_DRIFT([source]) == ["doc_drift"]
        assert f"Doc-OK: {doc}" in capsys.readouterr().err
        assert _REAL_IMPACTED_DOC_DRIFT([source, doc]) == []


class TestImpactedSideChecksWiring:
    """The extra tests and the harness run fail the gate after the tail; doc drift stops it before (QS-569)."""

    @pytest.fixture(autouse=True)
    def _warm_baseline(self, tmp_path: Path):
        db = tmp_path / ".testmondata"
        _testmon_db(db)
        with (
            patch.object(quality_gate, "TESTMON_DATA", db),
            patch.object(quality_gate, "COVERAGE_DATA", tmp_path / ".coverage"),
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
        ):
            yield

    @pytest.mark.parametrize(
        ("extra", "harness", "expected_rc", "last_line"),
        [
            ([], [], 0, None),
            (["extra_tests"], [], 1, "[impacted] FAIL (checks failed: extra_tests)"),
            ([], ["harness_tests"], 1, "[impacted] FAIL (checks failed: harness_tests)"),
            (["extra_tests"], ["harness_tests"], 1, "[impacted] FAIL (checks failed: extra_tests, harness_tests)"),
        ],
        ids=["all-pass", "extra-tests", "harness", "extra-and-harness"],
    )
    def test_a_side_failure_fails_a_passing_tail(
        self,
        extra: list[str],
        harness: list[str],
        expected_rc: int,
        last_line: str | None,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        paths = ["docs/workflow/overview.md"]
        order: list[str] = []

        def tail_step(**_k: Any) -> int:
            order.append("tail")
            return 0

        def harness_step(*_a: Any) -> list[str]:
            order.append("harness")
            return harness

        with (
            _patch_early_exit(paths),
            patch.object(quality_gate, "_impacted_doc_drift", return_value=[]) as drift,
            patch.object(quality_gate, "_impacted_extra_tests", return_value=extra) as extra_tests,
            patch.object(quality_gate, "_check_impacted_tail", side_effect=tail_step) as tail,
            patch.object(quality_gate, "_impacted_harness", side_effect=harness_step) as harness_mock,
        ):
            assert quality_gate.check_impacted() == expected_rc
        drift.assert_called_once_with(paths)
        # R11-18: the selection is computed once, and handed to both.
        extra_tests.assert_called_once_with(paths, "all")
        harness_mock.assert_called_once_with(paths, "all")
        tail.assert_called_once()
        assert order == ["tail", "harness"]  # D12
        if last_line:
            assert capsys.readouterr().err.splitlines()[-1] == last_line

    def test_a_product_only_change_set_computes_no_harness_selection(self) -> None:
        with (
            _patch_early_exit(["custom_components/quiet_solar/const.py"]),
            patch.object(quality_gate, "_harness_selection", side_effect=AssertionError("parsed")),
            patch.object(quality_gate, "_impacted_extra_tests", return_value=[]) as extra_tests,
            patch.object(quality_gate, "_check_impacted_tail", return_value=0),
        ):
            assert quality_gate.check_impacted() == 0
        extra_tests.assert_called_once_with(["custom_components/quiet_solar/const.py"], None)

    @pytest.mark.parametrize("tail", ["early-exit", "red", "self-heal", "no-base"])
    def test_the_harness_runs_after_any_tail(
        self, tail: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """AC-5 (h): the real `_impacted_harness`, its pytest stubbed red, runs after the tail whatever it returned."""
        monkeypatch.setattr(quality_gate, "_main_checkout_seed_marker", lambda: None)
        ran: list[list[str]] = []

        def stream(cmd: list[str], total_tests: int | None = None, env: Any = None) -> dict:
            ran.append(cmd)
            return {"name": "pytest", "passed": False, "returncode": 1, "detail": "FAILED tests/qs/x", "stderr": ""}

        paths = ["scripts/qs/agent_templates/_macros.md.j2"]
        tails = {
            "early-exit": None,
            "red": 1,
            "self-heal": 0,
            "no-base": 0,
        }
        patches = [
            _patch_early_exit(paths),
            patch.object(quality_gate, "_impacted_harness", _REAL_IMPACTED_HARNESS),
            patch.object(quality_gate, "_stream_pytest", side_effect=stream),
        ]
        if tail == "early-exit":
            patches.append(
                patch.object(quality_gate, "_resolve_diff_base", side_effect=AssertionError("early exit expected"))
            )
        elif tail == "no-base":
            patches.append(patch.object(quality_gate, "_resolve_diff_base", return_value=None))
        else:
            patches.append(patch.object(quality_gate, "_check_impacted_tail", return_value=tails[tail]))
        with contextlib.ExitStack() as stack:
            for item in patches:
                stack.enter_context(item)
            rc = quality_gate.check_impacted()
        assert rc == 1
        assert ran and all(_CONFCUT_HARNESS in cmd for cmd in ran)
        err = capsys.readouterr().err
        if tail == "early-exit":
            assert err.index("no Python files changed") < err.index("[harness]")
        assert "harness_tests" in err.splitlines()[-1]
        assert _HINT in err


# --------------------------------------------------------------------------- #
# QS-521 AC-9 / AC-12 — the lane check reads the project's prefix
# --------------------------------------------------------------------------- #

_SHIPPED_SETTINGS = Path(__file__).resolve().parent.parent / ".qs" / "settings.json"


def _ci_branch(branch: str):
    """A detached CI checkout: `git branch --show-current` is empty and `--branch` names the PR's branch."""

    def fake_run(cmd, **kwargs):
        assert cmd == ["git", "branch", "--show-current"]
        return subprocess.CompletedProcess(cmd, 0, stdout="\n", stderr="")

    return (
        patch.object(quality_gate, "_run", side_effect=fake_run),
        patch.object(quality_gate, "_is_ci", return_value=True),
    )


class TestLaneCheckPrefix:
    def _resolve(self, branch: str):
        run, ci = _ci_branch(branch)
        with run, ci:
            return _REAL_RESOLVE_LANE_ISSUE(branch)

    def test_shipped_settings_resolve_a_qs_branch(self, _lane_repo: Path) -> None:
        write_settings(_lane_repo, _SHIPPED_SETTINGS.read_text(encoding="utf-8"))
        assert self._resolve("QS_7") == (7, "QS_7")

    def test_another_prefix_resolves_its_own_branches_only(self, _lane_repo: Path) -> None:
        write_settings(_lane_repo, json.dumps({"project_prefix": "ZZ"}))
        assert self._resolve("ZZ_7") == (7, "ZZ_7")
        assert self._resolve("QS_7") is None

    def test_bad_settings_fail_the_lane_check_on_a_task_branch(self, _lane_repo: Path) -> None:
        path = write_settings(_lane_repo, "not json")
        run, ci = _ci_branch("ZZ_7")
        with run, ci, patch.object(quality_gate, "_resolve_lane_issue", _REAL_RESOLVE_LANE_ISSUE):
            res = quality_gate._check_lane_targets("ZZ_7")
        assert res.declaration_missing is not None
        assert res.declaration_missing.startswith("lane check FAILED: bad project settings")
        assert str(path) in res.declaration_missing
        assert res.warning is None

    def test_bad_settings_fail_locally_too(self, _lane_repo: Path) -> None:
        path = write_settings(_lane_repo, '{"project_prefix": "7x"}')

        def fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 0, stdout="ZZ_7\n", stderr="")

        with (
            patch.object(quality_gate, "_run", side_effect=fake_run),
            patch.object(quality_gate, "_is_ci", return_value=False),
            patch.object(quality_gate, "_resolve_lane_issue", _REAL_RESOLVE_LANE_ISSUE),
        ):
            res = quality_gate._check_lane_targets()
        assert res.declaration_missing is not None and str(path) in res.declaration_missing

    def test_another_branch_reads_no_settings(self, _lane_repo: Path) -> None:
        import project_settings  # type: ignore[import-not-found]

        write_settings(_lane_repo, "not json")
        run, ci = _ci_branch("main")
        with (
            run,
            ci,
            patch.object(quality_gate, "_resolve_lane_issue", _REAL_RESOLVE_LANE_ISSUE),
            patch.object(project_settings, "project_prefix", side_effect=AssertionError("read")),
            patch.object(quality_gate, "_change_set") as files_mock,
        ):
            res = quality_gate._check_lane_targets("main")
        assert res == quality_gate.LaneCheckResult(None, None, None)
        files_mock.assert_not_called()


def test_the_gate_sources_hold_the_settings_reader() -> None:
    assert "scripts/qs/project_settings.py" in quality_gate._GATE_SOURCES


# ---------------------------------------------------------------------------
# QS-540 D15 — the gate's base
# ---------------------------------------------------------------------------


class TestGateBase:
    """`_gate_base`: `GITHUB_BASE_REF`, else the task's `base:` label, else the setting, else `main`."""

    @pytest.fixture(autouse=True)
    def _setting(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
        """The project's setting is `beta-test`; a case may make it raise."""
        import project_settings  # type: ignore[import-not-found]
        import task_base  # type: ignore[import-not-found]

        state: dict[str, Any] = {"value": "beta-test", "error": None}

        def setting(main: Any, names: Any) -> str:
            if state["error"] is not None:
                raise project_settings.SettingsError(state["error"])
            return state["value"]

        monkeypatch.setattr(task_base, "setting", setting)
        monkeypatch.setattr(project_settings, "base_branch", lambda main: setting(main, None))
        return state

    @staticmethod
    def _task(labels: list[str] | None):  # type: ignore[no-untyped-def]
        return (
            patch.object(quality_gate, "_resolve_lane_issue", return_value=(7, "QS_7")),
            patch.object(quality_gate, "_fetch_lane_labels", return_value=labels),
        )

    def test_the_pr_base_in_ci_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GITHUB_BASE_REF", "integration")
        with patch.object(quality_gate, "_resolve_lane_issue", side_effect=AssertionError("no label read in CI")):
            assert _REAL_GATE_BASE() == "integration"

    def test_an_empty_pr_base_is_ignored(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GITHUB_BASE_REF", "")
        assert _REAL_GATE_BASE() == "beta-test"

    def test_the_label_of_a_task_branch(self) -> None:
        resolve, fetch = self._task(["kind:feature", "target:factory", "base:integration"])
        with resolve, fetch:
            assert _REAL_GATE_BASE() == "integration"

    @pytest.mark.parametrize("labels", [["kind:feature", "target:factory"], []])
    def test_no_label_gives_the_setting(self, labels: list[str], capsys: pytest.CaptureFixture[str]) -> None:
        resolve, fetch = self._task(labels)
        with resolve, fetch:
            assert _REAL_GATE_BASE() == "beta-test"
        assert "warning" not in capsys.readouterr().err

    def test_a_branch_that_is_no_task_gives_the_setting(self) -> None:
        with patch.object(quality_gate, "_fetch_lane_labels", side_effect=AssertionError("no label read")):
            assert _REAL_GATE_BASE() == "beta-test"

    @pytest.mark.parametrize(
        ("labels", "why"),
        [(None, "could not be read"), (["base:a", "base:b"], "base:a"), (["base:a..b"], "base:a..b")],
    )
    def test_unusable_labels_give_the_setting_with_a_warning(
        self, labels: list[str] | None, why: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        resolve, fetch = self._task(labels)
        with resolve, fetch:
            assert _REAL_GATE_BASE() == "beta-test"
        err = capsys.readouterr().err
        assert "warning" in err and why in err and "origin/beta-test" in err

    def test_names_that_cannot_be_read_give_the_setting_with_a_warning(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        import project_settings  # type: ignore[import-not-found]

        with patch.object(quality_gate, "_resolve_lane_issue", side_effect=project_settings.SettingsError("bad")):
            assert _REAL_GATE_BASE() == "beta-test"
        assert "warning" in capsys.readouterr().err

    def test_an_unreadable_setting_gives_main_with_a_warning(
        self, _setting: dict[str, Any], capsys: pytest.CaptureFixture[str]
    ) -> None:
        _setting["error"] = "/x/.qs/settings.json: not valid JSON"
        assert _REAL_GATE_BASE() == "main"
        err = capsys.readouterr().err
        assert "warning" in err and "not valid JSON" in err and "origin/main" in err

    def test_a_label_wins_over_an_unreadable_setting(self, _setting: dict[str, Any]) -> None:
        _setting["error"] = "broken"
        resolve, fetch = self._task(["base:integration"])
        with resolve, fetch:
            assert _REAL_GATE_BASE() == "integration"

    def test_the_base_is_resolved_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[int] = []

        def resolve() -> str:
            calls.append(1)
            return "integration"

        monkeypatch.setattr(quality_gate, "_resolve_gate_base", resolve)
        assert (_REAL_GATE_BASE(), _REAL_GATE_BASE()) == ("integration", "integration")
        assert calls == [1]

    def test_the_labels_are_read_once_per_process(self) -> None:
        """AC-11: the base and the lane check share one `gh issue view`, even uncached."""
        answer = _cp(0, stdout=json.dumps({"labels": [{"name": "base:integration"}]}))
        with patch.object(quality_gate, "_run", return_value=answer) as run:
            first = quality_gate._fetch_lane_labels(7, "QS_7")
            second = quality_gate._fetch_lane_labels(7, "QS_7")
        assert first == second == ["base:integration"]
        assert run.call_count == 1


class TestGateBaseConsumers:
    """Every consumer reads `_gate_base`: the ladder, the fetch, the TTL record, the messages."""

    @pytest.fixture(autouse=True)
    def _integration(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(quality_gate, "_gate_base", lambda: "integration")

    def test_the_ladder_walks_the_base(self, capsys: pytest.CaptureFixture[str]) -> None:
        router = TestResolveDiffBase._router({"origin/integration": 0, "origin/main": 0})
        with patch.object(quality_gate, "_run", side_effect=router) as run:
            assert quality_gate._resolve_diff_base() == "origin/integration"
        assert ["git", "fetch", "origin", "integration"] in [c.args[0] for c in run.call_args_list]
        assert "diff base: origin/integration" in capsys.readouterr().err

    def test_the_ladder_falls_back_to_the_local_base(self) -> None:
        router = TestResolveDiffBase._router({"origin/integration": 1, "integration": 0, "main": 0})
        with patch.object(quality_gate, "_run", side_effect=router):
            assert quality_gate._resolve_base_ladder() == "integration"

    def test_the_fetch_warning_names_the_base(self, capsys: pytest.CaptureFixture[str]) -> None:
        with patch.object(quality_gate, "_run", return_value=_cp(1)):
            quality_gate._fetch_base()
        assert "git fetch origin integration` failed/timed out" in capsys.readouterr().err

    @pytest.mark.parametrize(
        ("content", "skips"),
        [
            ("beef\t\tbranch 'integration' of https://host/fork\n", True),
            ("beef\t\tbranch 'main' of https://host/fork\n", False),
            ("beef\t\tbranch 'integration' of https://host/upstream\n", False),
        ],
    )
    def test_the_ttl_reads_the_record_of_the_base(
        self, tmp_path: Path, content: str, skips: bool, capsys: pytest.CaptureFixture[str]
    ) -> None:
        marker = TestFetchTtl._marker(tmp_path, age_seconds=30, content=content)
        router = TestResolveDiffBase._router(
            {"origin/integration": 0}, git_path=(0, str(marker)), remote_url=(0, "https://host/fork")
        )
        with patch.object(quality_gate, "_run", side_effect=router) as run:
            assert quality_gate._resolve_diff_base() == "origin/integration"
        assert (TestResolveDiffBase._fetch_calls(run) == []) is skips
        if skips:
            assert "origin/integration fetched" in capsys.readouterr().err

    def test_the_change_set_is_scoped_to_the_base(self) -> None:
        seen: list[list[str]] = []

        def run(cmd: list[str], *_a: Any, **_k: Any) -> subprocess.CompletedProcess[str]:
            seen.append(cmd)
            if cmd[:3] == ["git", "rev-parse", "--verify"]:
                return _cp(0 if cmd[3] == "origin/integration" else 1)
            if cmd[:2] == ["git", "merge-base"]:
                return _cp(0, stdout="abc123\n")
            return _cp(0, stdout="a.py\0")

        with patch.object(quality_gate, "_run", side_effect=run):
            assert quality_gate._change_set(untracked=False) == ["a.py"]
        assert ["git", "merge-base", "origin/integration", "HEAD"] in seen


# --- QS-547: the harness tests run on their own ---


_IGNORE_HARNESS = "--ignore=tests/qs"
_CONFCUT_HARNESS = "--confcutdir=tests/qs"
# QS-569 D7: the harness hint names `--quick` on the failing node ids, and the `::` form for one test.
_HINT = (
    "the harness tests run without the product conftest; rerun the failing ones: "
    "python scripts/qs/quality_gate.py --quick <their node ids>; "
    "debug one: pytest <node id> --confcutdir=tests/qs"
)


class TestHarnessSplit:
    """AC-2: every product pytest command ignores `tests/qs`; every `tests/qs` run is `_harness_cmd`'s."""

    @pytest.mark.parametrize(
        ("paths", "expected"),
        [
            (["tests"], (["tests"], ["tests/qs"])),
            (["tests/"], (["tests/"], ["tests/qs"])),
            (["."], (["."], ["tests/qs"])),
            (["tests/qs"], ([], ["tests/qs"])),
            (["tests/qs/"], ([], ["tests/qs/"])),
            (["tests/qs/x.py::t"], ([], ["tests/qs/x.py::t"])),
            (["tests/qs/agents/test_a.py"], ([], ["tests/qs/agents/test_a.py"])),
            (["tests/test_foo.py"], (["tests/test_foo.py"], [])),
            (["tests/test_foo.py::test_x"], (["tests/test_foo.py::test_x"], [])),
            (["tests/qsx/test_a.py"], (["tests/qsx/test_a.py"], [])),
            (["tests/test_foo.py", "tests/qs/x.py"], (["tests/test_foo.py"], ["tests/qs/x.py"])),
            (["tests", "tests/qs"], (["tests"], ["tests/qs"])),
        ],
        ids=lambda v: repr(v) if isinstance(v, list) else "",
    )
    def test_each_path_goes_to_its_side(self, paths: list[str], expected: tuple[list[str], list[str]]) -> None:
        assert quality_gate._split_test_paths(paths) == expected

    def test_absolute_paths_are_routed_the_same_way(self) -> None:
        root = quality_gate.REPO_ROOT
        assert quality_gate._split_test_paths([str(root / "tests" / "qs" / "x.py")]) == (
            [],
            [str(root / "tests" / "qs" / "x.py")],
        )
        assert quality_gate._split_test_paths([str(root / "tests")]) == (
            [str(root / "tests")],
            [str(root / "tests" / "qs")],
        )
        assert quality_gate._split_test_paths([str(root / "tests" / "test_a.py")]) == (
            [str(root / "tests" / "test_a.py")],
            [],
        )

    def test_a_symlinked_spelling_of_the_harness_is_the_harness(self, tmp_path: Path) -> None:
        """Review F-006: the path `--quick` accepts (it resolves) is routed by what it resolves to."""
        link = tmp_path / "link"
        link.symlink_to(quality_gate.REPO_ROOT, target_is_directory=True)
        root = quality_gate.REPO_ROOT
        # Review F-006 (round 2): pytest gets the canonical spelling, or it loads the product conftest by the other one.
        harness_file = str(link / "tests" / "qs" / "test_utils.py")
        assert quality_gate._split_test_paths([harness_file]) == ([], [str(root / "tests" / "qs" / "test_utils.py")])
        assert quality_gate._split_test_paths([str(link / "tests")]) == (
            [str(root / "tests")],
            [str(root / "tests" / "qs")],
        )
        node = f"{link / 'tests' / 'qs' / 'test_utils.py'}::test_x"
        assert quality_gate._split_test_paths([node]) == ([], [f"{root / 'tests' / 'qs' / 'test_utils.py'}::test_x"])

    def test_a_case_variant_of_the_harness_is_the_harness(self) -> None:
        if not (quality_gate.REPO_ROOT / "TESTS").exists():
            pytest.skip("a case-sensitive file system: the spelling names no harness file")
        canonical = str(quality_gate.REPO_ROOT / "tests" / "qs" / "test_utils.py")
        assert quality_gate._split_test_paths(["Tests/QS/test_utils.py"]) == ([], [canonical])

    def test_a_case_variant_harness_run_loads_no_product_conftest(self, tmp_path: Path) -> None:
        """Review F-006 (round 2): the command built for a case variant runs without the product conftest."""
        if not (quality_gate.REPO_ROOT / "TESTS").exists():
            pytest.skip("a case-sensitive file system: the spelling names no harness file")
        cmds: list[list[str]] = []

        def stream(cmd: list[str], total_tests: int | None = None) -> dict:
            cmds.append(cmd)
            return {"name": "pytest", "passed": True, "returncode": 0, "detail": "", "stderr": ""}

        with (
            patch.object(quality_gate, "_collect_test_count", return_value=1),
            patch.object(quality_gate, "_stream_pytest", side_effect=stream),
        ):
            quality_gate.check_pytest_files(["Tests/QS/test_utils.py"])
        [cmd] = cmds
        assert str(quality_gate.REPO_ROOT / "tests" / "qs" / "test_utils.py") in cmd

    def test_harness_cmd(self) -> None:
        assert quality_gate._harness_cmd(["tests/qs"], "-n", "auto") == [
            quality_gate.VENV_PYTHON,
            "-m",
            "pytest",
            "tests/qs",
            _CONFCUT_HARNESS,
            "-n",
            "auto",
        ]
        with pytest.raises(ValueError, match="no path"):
            quality_gate._harness_cmd([])

    def test_the_collect_probe_takes_the_invocations_flags(self) -> None:
        fake = _fake_popen(collect_stdout="3 tests collected\n")
        with patch.object(quality_gate.subprocess, "Popen", fake):
            assert quality_gate._collect_test_count(["/x/tests/qs"], _CONFCUT_HARNESS) == 3
        assert fake.calls[0][-2:] == ["/x/tests/qs", _CONFCUT_HARNESS]

    def test_the_stream_probe_counts_the_product_only(self) -> None:
        seen: list[tuple[list[str], tuple[str, ...]]] = []

        def count(targets: list[str], *extra: str) -> int:
            seen.append((targets, extra))
            return 3

        fake = _fake_popen(run_stdout="3 passed in 0.1s\n")
        with (
            patch.object(quality_gate, "_collect_test_count", side_effect=count),
            patch.object(quality_gate.subprocess, "Popen", fake),
        ):
            quality_gate._stream_pytest(["pytest"], total_tests=None)
        assert seen == [([str(quality_gate.TESTS_DIR)], (_IGNORE_HARNESS,))]


class TestCheckPytestFilesSides:
    """AC-2: `--quick` and the extra tests run each side in its own invocation; either side fails the verdict."""

    @staticmethod
    def _run(paths: list[str], fails: tuple[str, ...] = ()) -> tuple[dict, list[list[str]], list[tuple]]:
        cmds: list[list[str]] = []
        counts: list[tuple] = []

        def count(targets: list[str], *extra: str) -> int:
            counts.append((tuple(targets), extra))
            return 3

        def stream(cmd: list[str], total_tests: int | None = None) -> dict:
            cmds.append(cmd)
            side = "harness" if _CONFCUT_HARNESS in cmd else "product"
            ok = side not in fails
            return {
                "name": "pytest",
                "passed": ok,
                "returncode": 0 if ok else 1,
                "detail": "" if ok else f"{side} broke",
                "stderr": "" if ok else f"{side} stderr",
            }

        with (
            patch.object(quality_gate, "_has_xdist", return_value=True),
            patch.object(quality_gate, "_collect_test_count", side_effect=count),
            patch.object(quality_gate, "_stream_pytest", side_effect=stream),
        ):
            result = quality_gate.check_pytest_files(paths)
        return result, cmds, counts

    def test_a_product_path_runs_once_and_ignores_the_harness(self) -> None:
        result, cmds, counts = self._run(["tests/test_x.py"])
        assert result["passed"]
        [cmd] = cmds
        assert _IGNORE_HARNESS in cmd
        assert _CONFCUT_HARNESS not in cmd
        assert counts == [((str(quality_gate.REPO_ROOT / "tests/test_x.py"),), (_IGNORE_HARNESS,))]

    def test_a_harness_path_runs_once_through_harness_cmd(self) -> None:
        result, cmds, counts = self._run(["tests/qs/test_a.py"])
        assert result["passed"]
        [cmd] = cmds
        target = str(quality_gate.REPO_ROOT / "tests/qs/test_a.py")
        assert cmd[: len(quality_gate._harness_cmd([target]))] == quality_gate._harness_cmd([target])
        assert _IGNORE_HARNESS not in cmd
        assert counts == [((target,), (_CONFCUT_HARNESS,))]

    def test_mixed_paths_run_two_invocations(self) -> None:
        result, cmds, counts = self._run(["tests/test_x.py", "tests/qs/test_a.py"])
        assert result["passed"]
        assert [_IGNORE_HARNESS in cmd for cmd in cmds] == [True, False]
        assert [_CONFCUT_HARNESS in cmd for cmd in cmds] == [False, True]
        assert [extra for _, extra in counts] == [(_IGNORE_HARNESS,), (_CONFCUT_HARNESS,)]

    def test_tests_runs_the_product_and_the_harness(self) -> None:
        _, cmds, _ = self._run(["tests"])
        assert len(cmds) == 2
        assert str(quality_gate.REPO_ROOT / "tests") in cmds[0]
        assert str(quality_gate.REPO_ROOT / "tests" / "qs") in cmds[1]

    @pytest.mark.parametrize("failing", ["product", "harness"])
    def test_either_side_fails_the_verdict(self, failing: str) -> None:
        result, cmds, _ = self._run(["tests/test_x.py", "tests/qs/test_a.py"], fails=(failing,))
        assert len(cmds) == 2
        assert result["passed"] is False
        assert f"[{failing}] {failing} broke" in result["detail"]
        assert f"[{failing}] {failing} stderr" in result["stderr"]
        assert (_HINT in result["detail"]) is (failing == "harness")

    def test_the_hint_and_both_sides_lead_the_detail(self) -> None:
        """Review F-008: `--quick` prints the first 5 lines of `detail`; the sides and the hint come first."""
        tail = "\n".join(f"line {i}" for i in range(12))

        def stream(cmd: list[str], total_tests: int | None = None) -> dict:
            return {"name": "pytest", "passed": False, "returncode": 1, "detail": tail, "stderr": ""}

        with (
            patch.object(quality_gate, "_collect_test_count", return_value=3),
            patch.object(quality_gate, "_stream_pytest", side_effect=stream),
        ):
            result = quality_gate.check_pytest_files(["tests/test_x.py", "tests/qs/test_a.py"])
        head = result["detail"].split("\n")[:5]
        assert any(line.startswith("[product] FAIL") for line in head)
        assert any(line.startswith("[harness] FAIL") and _HINT in line for line in head)

    def test_both_sides_failing_report_both(self) -> None:
        result, _, _ = self._run(["tests"], fails=("product", "harness"))
        assert result["passed"] is False
        assert "[product] product broke" in result["detail"]
        assert "[harness] harness broke" in result["detail"]

    def test_quick_with_mixed_paths_fails_if_the_harness_fails(self, capsys: pytest.CaptureFixture[str]) -> None:
        def stream(cmd: list[str], total_tests: int | None = None) -> dict:
            ok = _CONFCUT_HARNESS not in cmd
            return {"name": "pytest", "passed": ok, "returncode": 0 if ok else 1, "detail": "", "stderr": ""}

        with (
            patch("sys.argv", ["quality_gate.py", "--quick", "tests/test_x.py", "tests/qs/test_a.py"]),
            patch.object(quality_gate, "_collect_test_count", return_value=1),
            patch.object(quality_gate, "_stream_pytest", side_effect=stream),
            pytest.raises(SystemExit) as exc,
        ):
            quality_gate.main()
        assert exc.value.code == 1
        assert _HINT in capsys.readouterr().out


class TestHarnessCiJob:
    """AC-2, AC-3: `--ci harness`, and the full run's `harness` check."""

    def test_ci_harness_runs_all_of_tests_qs_on_its_own(self, capsys: pytest.CaptureFixture[str]) -> None:
        steps = _Steps({"harness": 1})
        with patch.object(quality_gate, "_step", steps):
            assert quality_gate.ci_harness() == 1
        assert steps.cmd("harness") == quality_gate._harness_cmd(["tests/qs"], "-n", "auto")
        assert steps.env("harness")["TZ"] == "Europe/Paris"
        assert _HINT in capsys.readouterr().out

    def test_a_green_harness_job_prints_no_hint(self, capsys: pytest.CaptureFixture[str]) -> None:
        with patch.object(quality_gate, "_step", _Steps()):
            assert quality_gate.ci_harness() == 0
        assert _HINT not in capsys.readouterr().out

    def test_harness_is_a_ci_job_with_its_own_branch(self) -> None:
        assert "harness" in quality_gate.CI_JOBS
        with (
            patch.object(quality_gate, "ci_harness", return_value=3) as harness,
            patch.object(quality_gate, "ci_doc_drift") as drift,
        ):
            assert quality_gate.run_ci_job("harness", shard=None, artifacts=Path("."), branch=None) == 3
        harness.assert_called_once_with()
        drift.assert_not_called()

    def test_the_ci_flag_reaches_the_job(self) -> None:
        with (
            patch("sys.argv", ["quality_gate.py", "--ci", "harness"]),
            patch.object(quality_gate, "ci_harness", return_value=0) as harness,
            pytest.raises(SystemExit) as exc,
        ):
            quality_gate.main()
        assert exc.value.code == 0
        harness.assert_called_once_with()

    @pytest.mark.parametrize("name", ["full_suite", "ci_shard", "record_total"])
    def test_every_product_command_ignores_the_harness(self, name: str, tmp_path: Path) -> None:
        steps = _Steps()
        collected = subprocess.CompletedProcess([], 0, stdout="4 tests collected\n", stderr="")
        with (
            patch.object(quality_gate, "_step", steps),
            patch.object(quality_gate.subprocess, "run", return_value=collected) as run,
        ):
            if name == "full_suite":
                quality_gate.full_suite()
                cmd = steps.cmd("tests")
            elif name == "ci_shard":
                quality_gate.ci_shard(2, tmp_path)
                cmd = steps.cmd("shard 2/4")
            else:
                quality_gate._record_collected_total(tmp_path)
                cmd = run.call_args.args[0]
        assert _IGNORE_HARNESS in cmd
        # `--ignore` does not apply to a path named on the command line (R6-7).
        assert not [arg for arg in cmd if not arg.startswith("-") and "tests/qs" in arg]


# --- QS-547 task 3: the harness's testmon environment, selection and seed ---


class TestTestmonEnvironments:
    """D12, D14: the product reads `default` rows, the harness `harness` rows, in one file."""

    @pytest.mark.parametrize(
        ("envs", "default", "harness"),
        [
            ((), False, False),
            (("default",), True, False),
            (("harness",), False, True),
            (("default", "harness"), True, True),
        ],
        ids=["none", "default", "harness", "both"],
    )
    def test_env_seeded(self, tmp_path: Path, envs: tuple[str, ...], default: bool, harness: bool) -> None:
        db = _testmon_db(tmp_path / "db", envs=envs)
        assert quality_gate._testmon_env_seeded(db, "default") is default
        assert quality_gate._testmon_env_seeded(db, "harness") is harness

    def test_an_environment_without_rows_is_not_seeded(self, tmp_path: Path) -> None:
        db = _testmon_db(tmp_path / "db", tests=0, envs=("default", "harness"))
        assert quality_gate._testmon_env_seeded(db, "default") is False

    @pytest.mark.parametrize("state", ["missing", "corrupt", "wal"])
    def test_an_unusable_file_is_cold(self, tmp_path: Path, state: str) -> None:
        db = tmp_path / "db"
        if state == "corrupt":
            db.write_bytes(b"not a sqlite database")
        elif state == "wal":
            _testmon_db(db, envs=("default", "harness"))
            (tmp_path / "db-wal").write_bytes(b"frames")
        assert quality_gate._testmon_env_seeded(db, "harness") is False
        assert quality_gate._read_testmon_state(db).status == ("missing" if state == "missing" else "unreadable")

    @pytest.mark.parametrize(
        ("envs", "problem"),
        [
            (("default",), None),
            (("default", "harness"), None),
            (("harness",), "no test in the environment default"),
            ((), "no test"),
        ],
        ids=["default", "both", "harness-only", "none"],
    )
    def test_a_baseline_needs_default_rows_only(
        self, baseline_dir: Path, envs: tuple[str, ...], problem: str | None
    ) -> None:
        found = quality_gate._baseline_problem(_testmon_db(baseline_dir / "db", envs=envs))
        assert found is None if problem is None else problem in (found or "")

    def test_adopt_accepts_a_baseline_without_harness_rows(self, baseline_dir: Path) -> None:
        source = _testmon_db(baseline_dir / "source", note="adopted")
        assert quality_gate.adopt_testmon(source) == 0
        assert _db_note(quality_gate.TESTMON_DATA) == "adopted"

    def test_adopt_refuses_a_baseline_without_default_rows(self, baseline_dir: Path) -> None:
        source = _testmon_db(baseline_dir / "source", envs=("harness",))
        assert quality_gate.adopt_testmon(source) == 1

    @pytest.mark.parametrize(
        ("state", "select_all"),
        [("missing", True), ("harness-only", True), ("default", False), ("corrupt", False), ("wal", False)],
    )
    def test_the_product_pass_selects_all_without_default_rows(
        self, tmp_path: Path, state: str, select_all: bool
    ) -> None:
        """AC-5 (e): no product rows → select-all and the coverage reset; an unreadable file keeps today's reading."""
        db = tmp_path / ".testmondata"
        if state == "harness-only":
            _testmon_db(db, envs=("harness",))
        elif state == "default":
            _testmon_db(db)
        elif state == "corrupt":
            db.write_bytes(b"not a sqlite database")
        elif state == "wal":
            _testmon_db(db)
            (tmp_path / ".testmondata-wal").write_bytes(b"frames")
        with (
            patch.object(quality_gate, "TESTMON_DATA", db),
            patch.object(quality_gate, "COVERAGE_XML", tmp_path / "coverage.xml"),
            patch.object(quality_gate, "_reset_coverage_data") as reset,
            patch.object(quality_gate, "_stream_pytest", return_value={"passed": False}),
        ):
            verdict, ran_select_all = quality_gate._run_impacted_pass("origin/main")
        assert verdict == quality_gate._IMPACTED_TESTS_FAILED
        assert ran_select_all is select_all
        assert reset.called is select_all

    def test_warm_needs_default_rows(self, tmp_path: Path) -> None:
        db = tmp_path / ".testmondata"
        with patch.object(quality_gate, "TESTMON_DATA", db):
            _testmon_db(db, envs=("harness",))
            assert quality_gate._testmon_baseline_warm() is False
            db.unlink()
            _testmon_db(db, envs=("default", "harness"))
            assert quality_gate._testmon_baseline_warm() is True


def _put(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def closure_tree(tmp_path: Path) -> Path:
    """A small `scripts/qs` and `tests/qs` for D4's rule."""
    scripts = {
        "scripts/qs/check_doc_drift.py": "import names\n",
        "scripts/qs/quality_gate.py": "import subprocess\nsubprocess.run(['python', 'check_doc_drift.py'])\n",
        "scripts/qs/names.py": "X = 1\n",
        "scripts/qs/task_names.py": "Y = 1\n",
        "scripts/qs/finish_task.py": '"""Runs quality_gate.py, says the docstring only."""\nimport task_names\n',
        "scripts/qs/launchers/__init__.py": "",
        "scripts/qs/launchers/sessions.py": "Z = 1\n",
        "scripts/qs/launchers/claude.py": "from launchers import sessions\n",
        "scripts/qs/other/sessions.py": "W = 1\n",
        "scripts/qs/launch.py": "import subprocess\nsubprocess.run(['python', 'launchers/claude.py'])\n",
    }
    tests = {
        "tests/qs/__init__.py": "",
        "tests/qs/test_gate.py": "SCRIPT = 'scripts/qs/quality_gate.py'\n",
        "tests/qs/test_drift.py": "from pathlib import Path\nS = Path('x') / 'check_doc_drift.py'\n",
        "tests/qs/test_names.py": "S = 'task_names.py'\n",
        "tests/qs/test_docstring.py": '"""Runs quality_gate.py."""\n# also check_doc_drift.py in a comment\nX = 1\n',
        "tests/qs/test_launch.py": "S = 'launch.py'\n",
        "tests/qs/test_sessions_dir.py": "from pathlib import Path\nS = Path('s') / 'launchers' / 'sessions.py'\n",
        "tests/qs/test_sessions_bare.py": "S = 'sessions.py'\n",
        "tests/qs/_runner.py": "SCRIPT = 'quality_gate.py'\n",
        "tests/qs/test_via_helper.py": "from tests.qs._runner import SCRIPT\n",
        "tests/qs/sub/__init__.py": "",
        "tests/qs/sub/conftest.py": "SCRIPT = 'names.py'\n",
        "tests/qs/sub/test_under_conftest.py": "X = 1\n",
        "tests/qs/test_gone.py": "S = 'gone.py'\n",
        # F-002: a child process that imports the module by name.
        "tests/qs/test_child_import.py": "CODE = 'import sys; from launchers import sessions; print(1)'\n",
        "tests/qs/test_child_top.py": "CODE = 'import sys; import task_names'\n",
    }
    for rel, text in {**scripts, **tests}.items():
        _put(tmp_path, rel, text)
    return tmp_path


class TestSubprocessClosure:
    """AC-5 (d): a change to a module that tests run only as a subprocess selects their modules."""

    @staticmethod
    def _sel(root: Path, *changed: str) -> list[str]:
        return [p.removeprefix("tests/qs/") for p in quality_gate._subprocess_closure_tests(list(changed), root)]

    def test_a_script_run_by_another_script(self, closure_tree: Path) -> None:
        """check_doc_drift.py is run by quality_gate.py: the modules that run either are selected."""
        assert self._sel(closure_tree, "scripts/qs/check_doc_drift.py") == [
            "test_drift.py",
            "test_gate.py",
            "test_via_helper.py",
        ]

    def test_through_an_import(self, closure_tree: Path) -> None:
        """names.py is imported by check_doc_drift.py, which quality_gate.py runs; a conftest that names it covers its directory."""
        assert self._sel(closure_tree, "scripts/qs/names.py") == [
            "sub/test_under_conftest.py",
            "test_drift.py",
            "test_gate.py",
            "test_via_helper.py",
        ]

    def test_names_py_does_not_match_task_names_py(self, closure_tree: Path) -> None:
        assert "test_names.py" not in self._sel(closure_tree, "scripts/qs/names.py")
        assert self._sel(closure_tree, "scripts/qs/task_names.py") == ["test_child_top.py", "test_names.py"]

    def test_from_a_package_import_a_module_is_an_edge(self, closure_tree: Path) -> None:
        """`from launchers import sessions` (launchers/claude.py) is an edge to launchers/sessions.py."""
        assert self._sel(closure_tree, "scripts/qs/launchers/sessions.py") == [
            "test_child_import.py",
            "test_launch.py",
            "test_sessions_dir.py",
        ]

    def test_a_child_process_that_imports_the_module_by_name(self, closure_tree: Path) -> None:
        """Review F-002: `import <module>` / `from <package> import <module>` in a string run as a child process."""
        assert "test_child_import.py" in self._sel(closure_tree, "scripts/qs/launchers/sessions.py")
        assert "test_child_top.py" in self._sel(closure_tree, "scripts/qs/task_names.py")
        assert "test_child_top.py" not in self._sel(closure_tree, "scripts/qs/names.py")
        assert "test_child_import.py" not in self._sel(closure_tree, "scripts/qs/other/sessions.py")

    def test_on_the_real_tree_a_child_import_of_sessions_is_selected(self) -> None:
        selected = quality_gate._subprocess_closure_tests(["scripts/qs/launchers/sessions.py"], quality_gate.REPO_ROOT)
        assert "tests/qs/test_no_real_sessions_project.py" in selected

    def test_a_package_init_reaches_the_scripts_that_import_its_submodules(self, closure_tree: Path) -> None:
        """Review F-021: `import a.b` and `from a.b import x` run `a/__init__.py` too."""
        _put(closure_tree, "scripts/qs/deep.py", "from launchers.sessions import Z\n")
        _put(closure_tree, "scripts/qs/dotted.py", "import launchers.sessions\n")
        _put(closure_tree, "tests/qs/test_deep.py", "S = 'deep.py'\n")
        _put(closure_tree, "tests/qs/test_dotted.py", "S = 'dotted.py'\n")
        selected = self._sel(closure_tree, "scripts/qs/launchers/__init__.py")
        assert {"test_deep.py", "test_dotted.py"} <= set(selected)

    def test_a_shared_basename_needs_its_directory(self, closure_tree: Path) -> None:
        """`sessions.py` is not unique: a bare name does not select, the name with its directory does."""
        assert "test_sessions_bare.py" not in self._sel(closure_tree, "scripts/qs/launchers/sessions.py")
        assert "test_sessions_dir.py" not in self._sel(closure_tree, "scripts/qs/other/sessions.py")

    def test_docstrings_and_comments_do_not_count(self, closure_tree: Path) -> None:
        assert "test_docstring.py" not in self._sel(closure_tree, "scripts/qs/check_doc_drift.py")
        # finish_task.py names quality_gate.py in its docstring only: no edge.
        assert self._sel(closure_tree, "scripts/qs/quality_gate.py") == ["test_gate.py", "test_via_helper.py"]

    def test_a_deleted_module_matches_by_its_own_name(self, closure_tree: Path) -> None:
        assert self._sel(closure_tree, "scripts/qs/gone.py") == ["test_gone.py"]

    def test_only_scripts_qs_python_modules_count(self, closure_tree: Path) -> None:
        assert self._sel(closure_tree, "tests/qs/test_gate.py", "docs/x.md", "scripts/qs/agent_templates/a.j2") == []

    def test_on_the_real_tree_check_doc_drift_selects_the_gate_runners(self) -> None:
        """AC-5 (d), the pinned script-to-script edge, on this repository's own scripts."""
        selected = quality_gate._subprocess_closure_tests(["scripts/qs/check_doc_drift.py"], quality_gate.REPO_ROOT)
        runners = quality_gate._subprocess_closure_tests(["scripts/qs/quality_gate.py"], quality_gate.REPO_ROOT)
        assert runners
        assert set(runners) <= set(selected)


class TestHarnessSelection:
    """AC-5 (b), (c), (f), (g), (i): what the harness run takes beyond testmon."""

    @pytest.mark.parametrize(
        "paths",
        [
            None,
            ["scripts/worktree-setup.sh"],
            ["scripts/qs/agent_templates/qs-implement-task.md.j2"],
            ["docs/agents/concepts/charger-budgeting.md"],
            [".github/workflows/pr-quality.yml"],
            ["scripts/qs/utils.py", "docs/workflow/overview.md"],
            # Review F-029: the non-Python factory files the old extra-tests table pinned, on the real classifier.
            [".claude/commands/implement-task.md"],
            [".claude/settings.json"],
            [".qs/settings.json"],
            [".qs/traces-baseline.json"],
            ["docs/workflow/project-rules.md"],
            ["CLAUDE.md"],
            ["pyproject.toml"],
        ],
        ids=[
            "unknown",
            "worktree-setup",
            "template",
            "docs-agents",
            "workflow",
            "mixed",
            "command",
            "claude-settings",
            "qs-settings",
            "traces-baseline",
            "project-rules",
            "claude-md",
            "pyproject",
        ],
    )
    def test_what_testmon_cannot_follow_selects_all(self, paths: list[str] | None) -> None:
        assert quality_gate._harness_selection(paths) == "all"

    GUARDS = [
        "tests/qs/test_base_branch_guard.py",
        "tests/qs/test_task_names.py",
        "tests/qs/test_task_names_project.py",
    ]

    @staticmethod
    def _tree(tmp_path: Path, modules: int) -> Path:
        """`modules` test modules under tests/qs, the three script guards among them."""
        for i in range(modules - 3):
            _put(tmp_path, f"tests/qs/test_m{i}.py", "X = 1\n")
        for guard in TestHarnessSelection.GUARDS:
            _put(tmp_path, guard, "X = 1\n")
        _put(tmp_path, "tests/qs/_helper.py", "X = 1\n")
        _put(tmp_path, "scripts/qs/a.py", "X = 1\n")
        return tmp_path

    def test_below_half_gives_the_modules(self, tmp_path: Path) -> None:
        """AC-5 (g): 3 of 8 modules (one fewer than half) → the testmon pass plus those modules."""
        root = self._tree(tmp_path, 8)
        assert quality_gate._harness_selection(["scripts/qs/a.py"], root) == self.GUARDS

    def test_exactly_half_gives_all(self, tmp_path: Path) -> None:
        """AC-5 (g): 3 of 6 modules → one `--testmon-noselect` run."""
        root = self._tree(tmp_path, 6)
        assert quality_gate._harness_selection(["scripts/qs/a.py"], root) == "all"

    def test_guard_modules_count_once(self, tmp_path: Path) -> None:
        """AC-5 (g): the guards named by the rule and by the closure are one selection each."""
        root = self._tree(tmp_path, 8)
        _put(root, "tests/qs/test_task_names_project.py", "S = 'a.py'\n")
        assert quality_gate._harness_selection(["scripts/qs/a.py"], root) == self.GUARDS

    def test_a_missing_guard_module_is_not_selected(self, tmp_path: Path) -> None:
        root = self._tree(tmp_path, 8)
        (root / "tests/qs/test_base_branch_guard.py").unlink()
        assert quality_gate._harness_selection(["scripts/qs/a.py"], root) == self.GUARDS[1:]

    def test_the_guard_triggers_name_the_modules_that_scan_the_scripts(self) -> None:
        """The modules that read every script as text are where the triggers point (after <prefix>-548; review
        F-032: the main guard `test_only_a_main_stops` stayed in test_task_names.py)."""
        root = quality_gate.REPO_ROOT
        texts = "".join((root / path).read_text() for path in quality_gate._SCRIPT_GUARD_TESTS)
        for scan in (
            "def test_no_script_writes_the_prefix",
            "def test_only_a_main_stops",
            "def test_the_tree_names_no_base_branch",
        ):
            assert scan in texts, scan

    def test_a_script_change_selects_every_guard_module(self) -> None:
        selected = quality_gate._harness_selection(["scripts/qs/release.py"])
        assert selected == "all" or set(quality_gate._SCRIPT_GUARD_TESTS) <= set(selected)

    def test_a_harness_test_module_selects_the_guards_that_read_the_modules(self, tmp_path: Path) -> None:
        """AC-5 (i), QS-574 AC-9: the project-check guard and the literal guard read the modules as text, which
        testmon cannot follow."""
        root = self._tree(tmp_path, 8)
        _put(root, "tests/qs/test_project_check_guard.py", "X = 1\n")
        _put(root, "tests/qs/test_literal_guard.py", "X = 1\n")
        assert quality_gate._harness_selection(["tests/qs/agents/_rendered.py"], root) == [
            "tests/qs/test_literal_guard.py",
            "tests/qs/test_project_check_guard.py",
        ]

    @pytest.mark.parametrize(
        "paths",
        [
            ["custom_components/quiet_solar/const.py", "README.md"],
            ["custom_components/quiet_solar/strings.json"],
            ["README.md"],
            ["docs/stories/QS-12.story.md"],
        ],
    )
    def test_a_product_or_neutral_change_selects_nothing(self, tmp_path: Path, paths: list[str]) -> None:
        root = self._tree(tmp_path, 6)
        assert quality_gate._harness_selection(paths, root) == []

    @pytest.mark.parametrize(
        ("paths", "runs"),
        [
            (None, True),
            (["scripts/qs/utils.py"], True),
            (["tests/qs/test_utils.py"], True),
            # Review F-022: every harness run imports the `tests` package.
            (["tests/__init__.py"], True),
            (["docs/agents/concepts/charger-budgeting.md"], True),
            ([".github/workflows/pr-quality.yml"], True),
            (["custom_components/quiet_solar/const.py"], False),
            (["tests/test_solver.py"], False),
            (["README.md"], False),
            ([], False),
        ],
    )
    def test_harness_runs(self, paths: list[str] | None, runs: bool) -> None:
        assert quality_gate._harness_runs(paths) is runs


class TestImpactedHarness:
    """D12, D15, D17: the post-tail harness step, its runs and its verdict."""

    @pytest.fixture(autouse=True)
    def _isolated(self, tmp_path: Path) -> Iterator[None]:
        self.db = tmp_path / ".testmondata"
        with (
            patch.object(quality_gate, "TESTMON_DATA", self.db),
            patch.object(quality_gate, "_main_checkout_seed_marker", return_value=None),
            patch.object(quality_gate, "_pytest_workers", return_value=None),
        ):
            yield

    def _run(
        self, paths: list[str] | None, selection: Any, red: tuple[int, ...] = ()
    ) -> tuple[list[str], list[list[str]]]:
        cmds: list[list[str]] = []

        def stream(cmd: list[str], total_tests: int | None = None, env: Any = None) -> dict:
            cmds.append(cmd)
            ok = len(cmds) - 1 not in red
            return {
                "name": "pytest",
                "passed": ok,
                "returncode": 0 if ok else 1,
                "detail": "" if ok else "boom",
                "stderr": "",
            }

        with patch.object(quality_gate, "_stream_pytest", side_effect=stream):
            return _REAL_IMPACTED_HARNESS(paths, selection), cmds

    def test_all_is_one_noselect_run(self) -> None:
        _testmon_db(self.db, envs=("default", "harness"))
        failed, cmds = self._run(None, "all")
        assert failed == []
        assert cmds == [
            quality_gate._harness_cmd(
                ["tests/qs"],
                "--testmon",
                "--testmon-env=harness",
                "--testmon-noselect",
                "-q",
                "-o",
                "console_output_style=count",
            )
        ]

    def test_modules_run_after_the_testmon_pass(self) -> None:
        _testmon_db(self.db, envs=("default", "harness"))
        failed, cmds = self._run(["scripts/qs/utils.py"], ["tests/qs/test_task_names.py"])
        assert failed == []
        assert cmds[0] == quality_gate._harness_cmd(
            ["tests/qs"], "--testmon", "--testmon-env=harness", "-q", "-o", "console_output_style=count"
        )
        assert cmds[1] == quality_gate._harness_cmd(
            ["tests/qs/test_task_names.py"], "-q", "-o", "console_output_style=count"
        )

    def test_an_empty_selection_runs_the_testmon_pass_only(self) -> None:
        _testmon_db(self.db, envs=("default", "harness"))
        _, cmds = self._run(["scripts/generate_translations.py"], [])
        assert len(cmds) == 1 and "--testmon-noselect" not in cmds[0]

    @pytest.mark.parametrize("envs", [(), ("default",)], ids=["no-file", "product-only"])
    def test_a_cold_harness_environment_runs_everything_once(self, envs: tuple[str, ...]) -> None:
        """D14: a missing or dropped `harness` environment runs all of tests/qs, never fewer tests."""
        if envs:
            _testmon_db(self.db, envs=envs)
        _, cmds = self._run(["scripts/qs/utils.py"], ["tests/qs/test_task_names.py"])
        assert len(cmds) == 1 and "--testmon-noselect" in cmds[0]

    def test_the_selection_is_computed_when_not_given(self) -> None:
        with patch.object(quality_gate, "_harness_selection", return_value="all") as select:
            _, cmds = self._run(["scripts/worktree-setup.sh"], None)
        select.assert_called_once_with(["scripts/worktree-setup.sh"])
        assert "--testmon-noselect" in cmds[0]

    def test_a_product_change_set_runs_nothing(self) -> None:
        failed, cmds = self._run(["custom_components/quiet_solar/const.py"], None)
        assert (failed, cmds) == ([], [])

    @pytest.mark.parametrize("red", [(0,), (1,)], ids=["testmon-pass", "modules"])
    def test_either_run_failing_is_harness_tests(
        self, red: tuple[int, ...], capsys: pytest.CaptureFixture[str]
    ) -> None:
        _testmon_db(self.db, envs=("default", "harness"))
        failed, cmds = self._run(["scripts/qs/utils.py"], ["tests/qs/test_a.py"], red=red)
        assert failed == ["harness_tests"]
        assert len(cmds) == 2
        err = capsys.readouterr().err
        assert "[harness] boom" in err and _HINT in err and err.splitlines()[-1] == "[harness] FAIL"


class TestMainCheckoutSeedMarker:
    """D17, AC-6: `--impacted` prints what the main checkout's seed marker says, and never fails on it."""

    @pytest.fixture(autouse=True)
    def _main(self, tmp_path: Path) -> Iterator[None]:
        self.main = tmp_path / "main"
        self.main.mkdir()
        fake_ps = MagicMock()
        fake_ps.main_checkout_of.return_value = self.main
        with (
            patch.dict(sys.modules, {"project_settings": fake_ps}),
            patch.object(quality_gate, "TESTMON_DATA", tmp_path / ".testmondata"),
        ):
            yield

    def _write(self, marker: object) -> None:
        text = marker if isinstance(marker, str) else json.dumps(marker)
        (self.main / quality_gate.SEED_STATUS.name).write_text(text)

    def _impacted(self, paths: list[str] | None, capsys: pytest.CaptureFixture[str]) -> tuple[list[str], str]:
        with patch.object(quality_gate, "_stream_pytest", side_effect=AssertionError("no run")):
            failed = _REAL_IMPACTED_HARNESS(paths, [])
        return failed, capsys.readouterr().err

    @pytest.mark.parametrize(
        "marker",
        [
            None,
            "not json",
            {"state": "running", "pid": 2**30},
            {"state": "running", "pid": True},
            {"state": "running"},
            {"state": "incomplete", "harness_returncode": 1},
            {"state": "skipped"},
            {"state": "ok", "returncode": 0},
            {"state": "ok", "returncode": 1, "harness_returncode": 0},
        ],
        ids=[
            "missing",
            "unreadable",
            "running-dead",
            "running-bool",
            "running-no-pid",
            "incomplete",
            "skipped",
            "ok-old",
            "ok-green",
        ],
    )
    def test_quiet_states(self, marker: object, capsys: pytest.CaptureFixture[str]) -> None:
        if marker is not None:
            self._write(marker)
        failed, err = self._impacted(["custom_components/quiet_solar/const.py"], capsys)
        assert failed == []
        assert "[harness]" not in err

    def test_a_running_seed_is_reported_as_running(self, capsys: pytest.CaptureFixture[str]) -> None:
        self._write({"state": "running", "pid": os.getpid()})
        failed, err = self._impacted(["custom_components/quiet_solar/const.py"], capsys)
        assert failed == []
        assert "still running" in err and "FAIL" not in err

    @pytest.mark.parametrize(
        ("marker", "what"),
        [
            ({"state": "ok", "harness_returncode": 1, "finished": 1_765_000_000.0}, "FAIL (exit 1)"),
            ({"state": "ok", "harness_returncode": 0, "harness_problem": "no harness rows"}, "FAIL (no harness rows)"),
            ({"state": "ok", "harness_returncode": 3, "finished": "yesterday"}, "FAIL (exit 3)"),
            ({"state": "ok", "harness_returncode": -9}, "FAIL (exit -9)"),
        ],
        ids=["red", "problem", "bad-date", "killed"],
    )
    def test_a_red_seed_prints_the_fail_line_on_any_change_set(
        self, marker: dict, what: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        self._write(marker)
        failed, err = self._impacted(["custom_components/quiet_solar/const.py"], capsys)
        assert failed == []  # informational: the exit code does not change
        [line] = [ln for ln in err.splitlines() if ln.startswith("[harness]")]
        assert what in line
        assert quality_gate._SEED_TESTMON_CMD in line
        if isinstance(marker.get("finished"), float):
            assert datetime.fromtimestamp(marker["finished"]).strftime("%Y-%m-%d %H:%M") in line
        else:
            assert "at an unknown time" in line

    def test_a_failed_lookup_is_a_missing_marker(self, capsys: pytest.CaptureFixture[str]) -> None:
        broken = MagicMock()
        broken.main_checkout_of.side_effect = RuntimeError("no git")
        with patch.dict(sys.modules, {"project_settings": broken}):
            assert quality_gate._main_checkout_seed_marker() is None
        none = MagicMock()
        none.main_checkout_of.return_value = None
        with patch.dict(sys.modules, {"project_settings": none}):
            assert quality_gate._main_checkout_seed_marker() is None

    def test_the_marker_reader_takes_a_path(self, tmp_path: Path) -> None:
        self._write({"state": "ok"})
        assert quality_gate._read_seed_marker(self.main / quality_gate.SEED_STATUS.name) == {"state": "ok"}
        assert quality_gate._read_seed_marker(tmp_path / "nowhere") is None


_REAL_SEED_HARNESS = quality_gate._seed_harness
_SEED_FAILED_ID = "FAILED tests/qs/test_a.py::test_x - AssertionError: boom"


class TestSeedHarness:
    """The seed's table (Contracts), one test per row, with the real `_seed_harness`."""

    @pytest.fixture(autouse=True)
    def _checkout(self, baseline_dir: Path) -> Iterator[None]:
        self.root = baseline_dir
        self.current = _testmon_db(baseline_dir / ".testmondata", note="old")
        with (
            patch.object(quality_gate, "_testmon_available", return_value=True),
            patch.object(quality_gate, "_build_seed_testmon_cmd", return_value=["SEED_CMD"]),
            patch.object(quality_gate, "_collect_test_count", return_value=5),
            patch.object(quality_gate, "_pytest_workers", return_value=None),
        ):
            yield

    def _marker(self) -> dict:
        return json.loads(quality_gate.SEED_STATUS.read_text())

    def _runs(self, product_rc: int, harness_rc: int, *, harness_rows: bool = True, preempt: bool = False):
        calls: list[tuple[list[str], dict | None]] = []

        def fake(cmd: list[str], total_tests: int | None = None, env: dict[str, str] | None = None) -> dict:
            calls.append((cmd, env))
            if cmd == ["SEED_CMD"]:
                _testmon_db(quality_gate.SEED_SIDE, note="product")
                if preempt:
                    quality_gate.SEED_STATUS.write_text(json.dumps({"state": "running", "token": "winner"}))
                return {"returncode": product_rc}
            copy = quality_gate._harness_seed_path()
            assert env == {"TESTMON_DATAFILE": copy.name}
            if harness_rows:
                conn = sqlite3.connect(str(copy))
                conn.execute("INSERT INTO environment VALUES (9, 'harness', '', '3.14')")
                conn.execute("INSERT INTO test_execution (environment_id, note) VALUES (9, 'both')")
                conn.execute("UPDATE test_execution SET note = 'both'")
                conn.commit()
                conn.close()
            return {"returncode": harness_rc, "failed_ids": [_SEED_FAILED_ID] if harness_rc == 1 else []}

        return fake, calls

    def _seed(self, product_rc: int, harness_rc: int, **kw: Any) -> tuple[int, list, str]:
        fake, calls = self._runs(product_rc, harness_rc, **kw)
        with patch.object(quality_gate, "_stream_pytest", side_effect=fake):
            rc = quality_gate.seed_testmon()
        return rc, calls

    def _leftovers(self) -> list[str]:
        return sorted(p.name for p in self.root.glob(".testmondata.next*"))

    def test_a_crashed_product_run_installs_nothing_and_runs_no_harness(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc, calls = self._seed(2, 0)
        assert rc == 1
        assert len(calls) == 1
        assert _db_note(self.current) == "old"
        assert "harness_returncode" not in self._marker()
        assert "harness: FAIL" not in capsys.readouterr().err

    @pytest.mark.parametrize("product_rc", [0, 1])
    def test_a_green_harness_run_installs_both_environments(
        self, product_rc: int, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc, calls = self._seed(product_rc, 0)
        assert rc == 0
        assert calls[1][0] == quality_gate._harness_testmon_cmd(select=True)
        assert _db_note(self.current) == "both"
        assert quality_gate._testmon_env_seeded(self.current, "harness")
        marker = self._marker()
        assert (marker["state"], marker["returncode"], marker["harness_returncode"]) == ("ok", product_rc, 0)
        assert self._leftovers() == []
        assert "harness: FAIL" not in capsys.readouterr().err

    def test_failing_harness_tests_install_both_and_exit_4(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc, _ = self._seed(0, 1)
        assert rc == 4
        assert _db_note(self.current) == "both"
        assert self._marker()["harness_returncode"] == 1
        err = capsys.readouterr().err
        assert "harness: FAIL (exit 1)" in err and _HINT in err
        # QS-569 review F-003: the failing ids the hint tells to rerun are printed above it.
        assert err.index(f"[seed-testmon] {_SEED_FAILED_ID}\n") < err.index(_HINT)
        assert self._leftovers() == []

    def test_a_crashed_harness_run_installs_the_product_file(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc, _ = self._seed(0, 3)
        assert rc == 4
        assert _db_note(self.current) == "product"
        assert not quality_gate._testmon_env_seeded(self.current, "harness")
        marker = self._marker()
        assert (marker["state"], marker["harness_returncode"]) == ("ok", 3)
        assert "harness_problem" not in marker
        err = capsys.readouterr().err
        assert "harness: FAIL (exit 3)" in err and _HINT in err
        assert self._leftovers() == []

    @pytest.mark.parametrize("signal_rc", [-9, -15])
    def test_a_harness_run_killed_by_a_signal_installs_the_product_file(
        self, signal_rc: int, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Review F-001: a negative code is a crash, not a usable run."""
        rc, _ = self._seed(0, signal_rc)
        assert rc == 4
        assert _db_note(self.current) == "product"
        assert self._marker()["harness_returncode"] == signal_rc
        err = capsys.readouterr().err
        assert f"harness: FAIL (exit {signal_rc})" in err
        assert _HINT not in err  # review F-011: no test ran to completion, none to rerun
        assert self._leftovers() == []

    def test_finished_is_stamped_after_the_swap(self) -> None:
        """Review F-017: `finished` is set after the harness run and the swap."""
        swapped: list[float] = []
        real_install = quality_gate._install_baseline

        def install(new: Path) -> None:
            real_install(new)
            swapped.append(time.time())

        with patch.object(quality_gate, "_install_baseline", side_effect=install):
            assert self._seed(0, 0)[0] == 0
        assert swapped and self._marker()["finished"] >= swapped[0]

    def test_an_unusable_copy_installs_the_product_file(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc, _ = self._seed(0, 0, harness_rows=False)
        assert rc == 4
        assert _db_note(self.current) == "product"
        marker = self._marker()
        assert marker["harness_returncode"] == 0
        assert "no test in the environment harness" in marker["harness_problem"]
        err = capsys.readouterr().err
        assert "harness: FAIL (" in err
        assert _HINT not in err  # review F-011: the run passed, no test to rerun
        assert self._leftovers() == []

    def test_a_seed_preempted_after_its_product_run_runs_no_harness(self) -> None:
        rc, calls = self._seed(0, 0, preempt=True)
        assert rc == 1
        assert len(calls) == 1
        assert _db_note(self.current) == "old"
        assert self._marker() == {"state": "running", "token": "winner"}
        assert _db_note(quality_gate.SEED_SIDE) == "product"

    def test_a_seed_preempted_during_its_harness_run_touches_nothing(self) -> None:
        fake, _ = self._runs(0, 0)

        def taken_during_harness(cmd: list[str], total_tests: int | None = None, env: Any = None) -> dict:
            result = fake(cmd, total_tests, env)
            if cmd != ["SEED_CMD"]:
                quality_gate.SEED_STATUS.write_text(json.dumps({"state": "running", "token": "winner"}))
            return result

        with patch.object(quality_gate, "_stream_pytest", side_effect=taken_during_harness):
            assert quality_gate.seed_testmon() == 1
        assert _db_note(self.current) == "old"
        assert self._marker() == {"state": "running", "token": "winner"}
        assert quality_gate._harness_seed_path().exists()

    def test_an_unusable_product_file_runs_no_harness(self) -> None:
        def empty(cmd: list[str], total_tests: int | None = None, env: Any = None) -> dict:
            _testmon_db(quality_gate.SEED_SIDE, envs=("harness",))
            return {"returncode": 0}

        with patch.object(quality_gate, "_stream_pytest", side_effect=empty) as stream:
            assert quality_gate.seed_testmon() == 1
        assert stream.call_count == 1
        assert "no test in the environment default" in self._marker()["problem"]
        assert self._leftovers() == []

    def test_the_lock_held_at_the_copy_installs_the_product_file(self, capsys: pytest.CaptureFixture[str]) -> None:
        fake, _ = self._runs(0, 0)
        lock_calls = {"n": 0}
        real_lock = quality_gate._seed_lock

        @contextlib.contextmanager
        def lock() -> Iterator[bool]:
            lock_calls["n"] += 1
            if lock_calls["n"] == 3:  # claim, fold of the product file, then the copy
                yield False
                return
            with real_lock() as held:
                yield held

        with (
            patch.object(quality_gate, "_stream_pytest", side_effect=fake),
            patch.object(quality_gate, "_seed_lock", lock),
        ):
            assert quality_gate.seed_testmon() == 4
        assert _db_note(self.current) == "product"
        assert self._marker()["harness_problem"] == "the seed lock is held"
        err = capsys.readouterr().err
        assert "harness: FAIL (the seed lock is held)" in err
        assert _HINT not in err  # review F-011: no harness run, no test to rerun


@pytest.mark.integration
class TestHarnessEnvironmentIntegration:
    """AC-5 (a), (e), AC-6: two real testmon passes, `default` and `harness`, in one `.testmondata`."""

    PRODUCT = ("--ignore=tests/qs",)
    HARNESS = ("tests/qs", "--confcutdir=tests/qs", "--testmon-env=harness")

    @pytest.fixture
    def repo(self, tmp_path: Path) -> Path:
        if not quality_gate._testmon_available():
            pytest.skip("pytest-testmon not importable")
        repo = tmp_path / "repo"
        _put(repo, "pytest.ini", "[pytest]\n")  # R4-16: the data lands at the root, as here
        _put(repo, "pkg/__init__.py", "")
        _put(repo, "pkg/calc.py", "def add(a, b):\n    return a + b\n")
        _put(repo, "pkg/h.py", "def h():\n    return 1\n")
        _put(repo, "tests/test_calc.py", "from pkg.calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n")
        _put(
            repo,
            "tests/conftest.py",
            "raise RuntimeError('the product conftest is never loaded by the harness pass')\n",
        )
        _put(repo, "tests/qs/test_h.py", "from pkg.h import h\n\n\ndef test_h():\n    assert h() == 1\n")
        return repo

    def _envs(self, repo: Path) -> tuple[bool, bool]:
        db = repo / ".testmondata"
        return quality_gate._testmon_env_seeded(db, "default"), quality_gate._testmon_env_seeded(db, "harness")

    def test_each_pass_keeps_to_its_environment(self, repo: Path) -> None:
        (repo / "tests" / "conftest.py").write_text("")
        product = _run_testmon(repo, *self.PRODUCT)
        assert _selected_count(product) == 1, product.stdout + product.stderr
        harness = _run_testmon(repo, *self.HARNESS, "--testmon-noselect")
        assert _selected_count(harness) == 1, harness.stdout + harness.stderr
        assert self._envs(repo) == (True, True)
        # (a) the harness pass selects the test whose in-process code changed, the product pass nothing.
        (repo / "pkg" / "h.py").write_text("def h():\n    return 1 + 0\n")
        assert _selected_count(_run_testmon(repo, *self.HARNESS)) == 1
        assert _selected_count(_run_testmon(repo, *self.PRODUCT)) == 0
        assert self._envs(repo) == (True, True)  # neither pass erases the other's data
        # R3-19, R7-12: a second run in a row is warm on both sides: no `-wal` left, both select 0.
        assert not (repo / ".testmondata-wal").exists() or (repo / ".testmondata-wal").stat().st_size == 0
        assert _selected_count(_run_testmon(repo, *self.HARNESS)) == 0
        assert _selected_count(_run_testmon(repo, *self.PRODUCT)) == 0
        with patch.object(quality_gate, "TESTMON_DATA", repo / ".testmondata"):
            assert quality_gate._testmon_baseline_warm() is True
            assert quality_gate._testmon_env_seeded(quality_gate.TESTMON_DATA, "harness") is True

    def test_the_harness_pass_never_loads_the_product_conftest(self, repo: Path) -> None:
        harness = _run_testmon(repo, *self.HARNESS)
        assert _selected_count(harness) == 1, harness.stdout + harness.stderr

    def test_harness_rows_alone_make_the_product_pass_select_all(self, repo: Path) -> None:
        """(e): a file with harness rows only is no product baseline."""
        (repo / "tests" / "conftest.py").write_text("")
        _run_testmon(repo, *self.HARNESS)
        assert self._envs(repo) == (False, True)
        with (
            patch.object(quality_gate, "TESTMON_DATA", repo / ".testmondata"),
            patch.object(quality_gate, "COVERAGE_XML", repo / "coverage.xml"),
            patch.object(quality_gate, "_reset_coverage_data") as reset,
            patch.object(quality_gate, "_stream_pytest", return_value={"passed": False}),
        ):
            assert quality_gate._testmon_baseline_warm() is False
            assert quality_gate._run_impacted_pass("HEAD")[1] is True
        reset.assert_called_once()
        assert _selected_count(_run_testmon(repo, *self.PRODUCT)) == 1


# --------------------------------------------------------------------------- #
# QS-569 — the failing tests named, and the harness hint
# --------------------------------------------------------------------------- #

_SUMMARY_IDS = [f"FAILED tests/test_x.py::test_{i} - AssertionError: assert {i} == {i + 1}" for i in range(20)] + [
    "ERROR tests/test_x.py::test_setup - RuntimeError: boom"
]
_LOG_LINE = "ERROR    x:y.py:1 msg"
_RED_STDOUT = (
    "FFFFFFFFFFFFFFFFFFFFE [21/21]\n"
    "------------------------------ Captured log call -------------------------------\n"
    f"{_LOG_LINE}\n"
    "=========================== short test summary info ============================\n"
    + "\n".join(_SUMMARY_IDS)
    + "\n========================= 20 failed, 1 error in 0.12s ==========================\n"
)
_GREEN_STDOUT = "... [3/3]\n3 passed in 0.01s\n"


class TestFailingTestIds:
    """QS-569 AC-4: a failing pytest run of `--quick` or `--impacted` names every failing test, whole."""

    def test_the_stubbed_ids_do_not_fit_the_tail(self) -> None:
        assert len("\n".join(_SUMMARY_IDS)) > 500

    def test_stream_pytest_reads_the_short_summary_only(self) -> None:
        fake = _fake_popen(run_stdout=_RED_STDOUT, run_returncode=1)
        with patch.object(quality_gate.subprocess, "Popen", fake):
            result = quality_gate._stream_pytest(["pytest"], total_tests=21)
        assert result["failed_ids"] == _SUMMARY_IDS

    def test_a_passing_run_has_no_ids(self) -> None:
        fake = _fake_popen(run_stdout=_GREEN_STDOUT)
        with patch.object(quality_gate.subprocess, "Popen", fake):
            result = quality_gate._stream_pytest(["pytest"], total_tests=3)
        assert result["failed_ids"] == []

    def test_a_failing_run_without_a_summary_has_no_ids(self) -> None:
        fake = _fake_popen(run_stdout=f"{_LOG_LINE}\nFAILED tests/a.py::t - before the summary\n", run_returncode=2)
        with patch.object(quality_gate.subprocess, "Popen", fake):
            result = quality_gate._stream_pytest(["pytest"], total_tests=3)
        assert result["failed_ids"] == []

    def test_the_product_pass(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        fake = _fake_popen(run_stdout=_RED_STDOUT, run_returncode=1)
        with (
            patch.object(quality_gate, "TESTMON_DATA", tmp_path / ".testmondata"),
            patch.object(quality_gate, "COVERAGE_XML", tmp_path / "coverage.xml"),
            patch.object(quality_gate, "_reset_coverage_data"),
            patch.object(quality_gate, "_build_testmon_cmd", return_value=["pytest"]),
            patch.object(quality_gate.subprocess, "Popen", fake),
        ):
            verdict, _ = quality_gate._run_impacted_pass("origin/main")
        assert verdict == quality_gate._IMPACTED_TESTS_FAILED
        err = capsys.readouterr().err
        assert _LOG_LINE not in err
        assert err.splitlines()[-len(_SUMMARY_IDS) - 1 :] == [
            *(f"[impacted] {line}" for line in _SUMMARY_IDS),
            "[impacted] FAIL (selected tests failed)",
        ]

    def test_a_product_pass_without_a_summary_prints_its_output(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Review F-005/F-006: a run that writes no short summary (a conftest that cannot be imported) still says why."""
        red = {
            "passed": False,
            "returncode": 4,
            "detail": "no tests ran in 0.01s",
            "stderr": "ImportError while loading conftest 'tests/conftest.py'.",
            "failed_ids": [],
        }
        with (
            patch.object(quality_gate, "TESTMON_DATA", tmp_path / ".testmondata"),
            patch.object(quality_gate, "COVERAGE_XML", tmp_path / "coverage.xml"),
            patch.object(quality_gate, "_reset_coverage_data"),
            patch.object(quality_gate, "_build_testmon_cmd", return_value=["pytest"]),
            patch.object(quality_gate, "_stream_pytest", return_value=red),
        ):
            verdict, _ = quality_gate._run_impacted_pass("origin/main")
        assert verdict == quality_gate._IMPACTED_TESTS_FAILED
        assert capsys.readouterr().err.splitlines()[-3:] == [
            "[impacted] no tests ran in 0.01s",
            "[impacted] ImportError while loading conftest 'tests/conftest.py'.",
            "[impacted] FAIL (selected tests failed)",
        ]

    @staticmethod
    def _run_files(stdout: str, rc: int) -> contextlib.ExitStack:
        """A `check_pytest_files` run whose every pytest prints `stdout` and exits `rc`."""
        fake = _fake_popen(run_stdout=stdout, run_returncode=rc)
        stack = contextlib.ExitStack()
        stack.enter_context(patch.object(quality_gate, "_collect_test_count", return_value=21))
        stack.enter_context(patch.object(quality_gate, "_pytest_workers", return_value=None))
        stack.enter_context(patch.object(quality_gate.subprocess, "Popen", fake))
        return stack

    @pytest.mark.parametrize(
        ("extra", "labels"),
        [
            (["tests/test_dashboard_rendering.py"], [""]),
            (["tests/test_quality_gate.py", "tests/qs/test_project_traces_project.py"], ["[product] ", "[harness] "]),
        ],
        ids=["product-only", "both-sides"],
    )
    def test_the_extra_tests(self, extra: list[str], labels: list[str], capsys: pytest.CaptureFixture[str]) -> None:
        with (
            self._run_files(_RED_STDOUT, 1),
            patch.object(quality_gate, "_impacted_extra_test_paths", return_value=extra),
        ):
            assert _REAL_IMPACTED_EXTRA_TESTS(["x.py"]) == ["extra_tests"]
        err = capsys.readouterr().err
        assert _LOG_LINE not in err
        ids = [f"[extra-tests] {label}{line}" for label in labels for line in _SUMMARY_IDS]
        assert err.splitlines()[-len(ids) - 2 :] == [
            *ids,
            f"[extra-tests] rerun: python scripts/qs/quality_gate.py --quick {' '.join(extra)}",
            "[extra-tests] FAIL",
        ]

    def test_the_harness_run(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        """The ids of both runs together, after the output of both, before the hint."""
        db = tmp_path / ".testmondata"
        _testmon_db(db, envs=("default", "harness"))
        fake = _fake_popen(run_stdout=_RED_STDOUT, run_returncode=1)
        with (
            patch.object(quality_gate, "TESTMON_DATA", db),
            patch.object(quality_gate, "_main_checkout_seed_marker", return_value=None),
            patch.object(quality_gate, "_pytest_workers", return_value=None),
            patch.object(quality_gate.subprocess, "Popen", fake),
        ):
            assert _REAL_IMPACTED_HARNESS(["scripts/qs/utils.py"], ["tests/qs/test_a.py"]) == ["harness_tests"]
        assert len(fake.calls) == 2
        err = capsys.readouterr().err
        assert _LOG_LINE not in err
        ids = [f"[harness] {line}" for line in _SUMMARY_IDS] * 2
        assert err.splitlines()[-len(ids) - 2 :] == [*ids, f"[harness] {_HINT}", "[harness] FAIL"]

    @pytest.mark.parametrize(
        ("paths", "labels"),
        [
            (["tests/test_x.py"], [""]),
            (["tests/test_x.py", "tests/qs/test_a.py"], ["[product] ", "[harness] "]),
        ],
        ids=["product-only", "both-sides"],
    )
    def test_quick(self, paths: list[str], labels: list[str], capsys: pytest.CaptureFixture[str]) -> None:
        with (
            self._run_files(_RED_STDOUT, 1),
            patch("sys.argv", ["quality_gate.py", "--quick", *paths]),
            pytest.raises(SystemExit) as exc,
        ):
            quality_gate.main()
        assert exc.value.code == 1
        out = capsys.readouterr().out
        assert _LOG_LINE not in out
        ids = [f"         {label}{line}" for label in labels for line in _SUMMARY_IDS]
        assert out.splitlines()[-len(ids) - 2 :] == [*ids, "", f"FAILED gates: pytest --quick ({len(paths)} path(s))"]

    def test_a_passing_quick_prints_no_id(self, capsys: pytest.CaptureFixture[str]) -> None:
        with (
            self._run_files(_GREEN_STDOUT, 0),
            patch("sys.argv", ["quality_gate.py", "--quick", "tests/test_x.py"]),
            pytest.raises(SystemExit) as exc,
        ):
            quality_gate.main()
        assert exc.value.code == 0
        assert "FAILED tests/" not in capsys.readouterr().out


def test_the_harness_hint_is_the_contract() -> None:
    """QS-569 AC-5: the hint reruns the failing ids through `--quick`, and never offers the whole directory."""
    assert quality_gate._HARNESS_HINT == _HINT
    assert "pytest tests/qs --confcutdir=tests/qs" not in quality_gate._HARNESS_HINT

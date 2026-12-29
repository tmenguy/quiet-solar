"""Tests for quality_gate.py."""

from __future__ import annotations

import contextlib
import importlib.metadata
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

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import ci_reconcile_shards
import quality_gate

QG_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "quality_gate"


def _copy_gate(root: Path) -> Path:
    """Copy the gate to its place under `root`; return the copy. It needs no other file to load."""
    (root / "scripts").mkdir(parents=True)
    return Path(shutil.copy2(SCRIPTS_DIR / "quality_gate.py", root / "scripts" / "quality_gate.py"))


# --- Helpers ---


_DEFAULT_EARLY_EXIT_PATHS = ["custom_components/quiet_solar/home_model/load.py"]


# No `check_impacted` test runs the extra tests for real; `TestImpactedExtraTests` calls this reference.
_REAL_IMPACTED_EXTRA_TESTS = quality_gate._impacted_extra_tests


@pytest.fixture(autouse=True)
def _extra_tests_isolated():
    """The extra tests pass, without running."""
    with patch.object(quality_gate, "_impacted_extra_tests", return_value=True):
        yield


_REAL_GATE_JOURNAL = quality_gate._gate_journal


@pytest.fixture(autouse=True)
def _nothing_handed_down(monkeypatch: pytest.MonkeyPatch):
    """No test reads the change set of the run it is part of, nor the base of CI's pull request."""
    for name in ("GITHUB_BASE_REF", "SPH_BASE", "SPH_CHANGED_FILES"):
        monkeypatch.delenv(name, raising=False)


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


def _changed(paths: list[str] | None = _DEFAULT_EARLY_EXIT_PATHS, base: str | None = "origin/main") -> Any:
    """The change set a test hands to `check_impacted`: by default one `.py` path, so that the non-`.py` early exit
    provably does not fire."""
    return quality_gate._ChangeSet(base, paths)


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

    def test_a_bare_run_collects_the_projects_tests_alone(self, tmp_path: Path) -> None:
        """`testpaths`: a bare `pytest` from the root never collects the harness's tests under these settings."""
        shutil.copy(SCRIPTS_DIR.parent / "pytest.ini", tmp_path)
        for name in ("tests/test_b.py", "SPHarness/tests/test_a.py"):
            (tmp_path / name).parent.mkdir(parents=True)
            (tmp_path / name).write_text("def test_x():\n    pass\n", encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
            cwd=tmp_path,
            env={key: value for key, value in os.environ.items() if key != "PYTEST_ADDOPTS"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert [line for line in result.stdout.splitlines() if "::" in line] == ["tests/test_b.py::test_x"]


# --- QS-634: ruff and mypy, started at the root with no path, leave the submodule out ---


def _bare_run(tmp_path: Path, *args: str) -> str:
    """The report of a tool started with no path but `.`, under the root's settings: one fault in the project's file,
    the same in the harness's."""
    shutil.copy(SCRIPTS_DIR.parent / "pyproject.toml", tmp_path)
    for name in ("scripts/ours.py", "SPHarness/scripts/theirs.py"):
        (tmp_path / name).parent.mkdir(parents=True)
        (tmp_path / name).write_text("print(undefined_name)\n", encoding="utf-8")
    result = subprocess.run(
        [quality_gate.VENV_PYTHON, "-m", *args, "."], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert result.returncode == 1, result.stdout + result.stderr
    return result.stdout


def test_a_bare_ruff_run_leaves_the_harness_out(tmp_path: Path) -> None:
    out = _bare_run(tmp_path, "ruff", "check", "--no-cache")
    assert "ours.py" in out
    assert "theirs.py" not in out


def test_a_bare_mypy_run_leaves_the_harness_out(tmp_path: Path) -> None:
    out = _bare_run(tmp_path, "mypy", f"--cache-dir={os.devnull}")
    assert "ours.py" in out
    assert "theirs.py" not in out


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
            ["tests/test_solver.py"],
            ["tests/test_solver.py", "tests/test_constraints.py"],
            ["tests/ha_tests"],
            ["tests/test_solver.py", "tests/ha_tests"],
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
            patch("sys.argv", ["quality_gate.py", "--quick", "tests/test_solver.py"]),
            patch.object(quality_gate, "check_ruff_lint") as mock_ruff_lint,
            patch.object(quality_gate, "check_ruff_format") as mock_ruff_format,
            patch.object(quality_gate, "check_mypy") as mock_mypy,
            patch.object(quality_gate, "check_translations") as mock_trans,
            patch.object(quality_gate, "full_suite") as mock_full_pytest,
            patch.object(quality_gate, "check") as mock_check,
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
            mock_check,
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
            patch.object(quality_gate, "_run", return_value=_cp(0)),
            patch("sys.argv", ["quality_gate.py", "--quick", "tests/test_solver.py"]),
            patch.object(quality_gate, "check_pytest_files", return_value=result),
            pytest.raises(SystemExit) as exc_info,
        ):
            quality_gate.main()
        assert exc_info.value.code == expected_exit

    def test_quick_without_pytest_is_exit_2(self, capsys: pytest.CaptureFixture[str]) -> None:
        """No test ran: "could not run", not "failed"."""
        with (
            patch("sys.argv", ["quality_gate.py", "--quick", "tests/test_solver.py"]),
            patch.object(quality_gate, "check_pytest_files", return_value={"name": "pytest", "passed": False}),
            patch.object(quality_gate, "_run", return_value=_cp(1)),
            pytest.raises(SystemExit) as exc_info,
        ):
            quality_gate.main()
        assert exc_info.value.code == 2
        captured = capsys.readouterr()
        assert "rerun: bash scripts/project/verify.sh test" in captured.out
        assert "not all importable: pytest" in captured.err

    @pytest.mark.parametrize("path", ["tests/test_nope_typo.py", "tests/test_nope_typo.py::test_a"])
    def test_quick_refuses_a_file_that_does_not_exist(self, path: str, capsys: pytest.CaptureFixture[str]) -> None:
        """A mistyped path is a wrong call, not a failing test (review F-009)."""
        with patch("sys.argv", ["quality_gate.py", "--quick", path]), pytest.raises(SystemExit) as exc_info:
            quality_gate.main()
        assert exc_info.value.code == 2
        assert f"--quick path does not exist: {path}" in capsys.readouterr().err

    @pytest.mark.parametrize("path", ["SPHarness/tests/test_a.py::test_b", "SPHarness/tests"])
    def test_quick_refuses_a_test_of_the_harness(self, path: str, capsys: pytest.CaptureFixture[str]) -> None:
        """`--ignore` does not apply to a path named on the command line: the harness runs its tests itself."""
        with patch("sys.argv", ["quality_gate.py", "--quick", path]), pytest.raises(SystemExit) as exc_info:
            quality_gate.main()
        assert exc_info.value.code == 2
        assert "is a test of the harness" in capsys.readouterr().err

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
                ["quality_gate.py", "--quick", "tests/test_solver.py", "tests/ha_tests"],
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
            patch("sys.argv", ["quality_gate.py", "--quick", "tests/test_solver.py"]),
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
    """`_impacted_tooling_available` probes the venv for what the run needs: testmon, pytest-cov, diff_cover."""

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
        assert all(name in cmd[-1] for name in ("diff_cover", "testmon", "pytest_cov"))

    def test_the_probe_reads_the_interpreters_packages(self) -> None:
        """One probe for every "is the tool there" question (review F-007)."""
        with patch.object(quality_gate, "VENV_PYTHON", sys.executable):
            assert quality_gate._importable("json", "pytest") is True
            assert quality_gate._importable("json", "no_such_module_anywhere") is False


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
        """review-fix MF1: the testmon self-tests; QS-547: the harness's tests, its own run. Nothing else."""
        with patch.object(quality_gate, "_pytest_workers", return_value=None):
            cmd = quality_gate._build_testmon_cmd()
        ignores = [a for a in cmd if a.startswith("--ignore=")]
        assert ignores == [f"--ignore={quality_gate.TESTS_DIR / 'test_quality_gate.py'}", _IGNORE_HARNESS]
        assert not _harness_paths(cmd)

    def test_testmon_cmd_prints_counted_progress(self) -> None:
        """QS-290 (S-5): `[current/total]`, from which `_stream_pytest` learns the selection's size."""
        with patch.object(quality_gate, "_pytest_workers", return_value=None):
            cmd = quality_gate._build_testmon_cmd()
        assert cmd[-3:] == ["-q", "-o", "console_output_style=count"]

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

    def test_tooling_missing_returns_2(self) -> None:
        with patch.object(quality_gate, "_impacted_tooling_available", return_value=False):
            assert quality_gate.check_impacted(_changed()) == 2

    @pytest.mark.parametrize(("passed", "code"), [(True, 0), (False, 1)])
    def test_with_no_base_the_tests_run_and_the_coverage_is_skipped(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], passed: bool, code: int
    ) -> None:
        """QS-616 D10: offline or in a fresh clone, the selected tests run all the same, whatever they cover."""
        xml = tmp_path / "coverage.xml"

        def stream(*_a: object, **_k: object) -> dict:
            xml.write_text("<coverage/>")
            return {"name": "pytest", "passed": passed}

        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "COVERAGE_XML", xml),
            patch.object(quality_gate, "_build_testmon_cmd", return_value=["pytest"]),
            patch.object(quality_gate, "_stream_pytest", side_effect=stream) as run,
            patch.object(quality_gate, "_run", return_value=_cp(1)) as git,
        ):
            assert quality_gate.check_impacted(_changed(None, base=None)) == code
        run.assert_called_once()
        assert [call.args[0] for call in git.call_args_list] == [["git", "merge-base", "origin/main", "HEAD"]]
        assert "warning: no base to compare with" in capsys.readouterr().err

    def test_selected_tests_fail_returns_1(self) -> None:
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            # Isolate _run to the diff-cover call: the cmd builder probes
            # xdist via _run, so stub it (it is unit-tested separately).
            patch.object(quality_gate, "_build_testmon_cmd", return_value=["pytest"]),
            patch.object(quality_gate, "_stream_pytest", return_value={"name": "pytest", "passed": False}),
            patch.object(quality_gate, "_run") as mock_run,
        ):
            assert quality_gate.check_impacted(_changed()) == 1
        mock_run.assert_not_called()  # diff-cover never runs if tests failed

    def test_diff_coverage_below_100_returns_1(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        xml = tmp_path / "coverage.xml"
        absent_db = tmp_path / ".testmondata"  # never created → select-all, no self-heal

        def _emit_xml(*_a: object, **_k: object) -> dict:
            xml.write_text("<coverage/>")  # simulate pytest-cov writing a fresh report
            return {"name": "pytest", "passed": True}

        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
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
            assert quality_gate.check_impacted(_changed()) == 1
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
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "COVERAGE_XML", xml),
            patch.object(quality_gate, "_build_testmon_cmd", return_value=["pytest"]),
            patch.object(quality_gate, "_stream_pytest", side_effect=_emit_xml),
            patch.object(quality_gate, "_run", return_value=_cp(124, stderr="timed out after 60.0s")),
        ):
            assert quality_gate.check_impacted(_changed()) == 1
        err = capsys.readouterr().err
        assert "diff-cover timed out" in err
        assert "changed lines <100%" not in err

    def test_missing_coverage_xml_returns_1(self, tmp_path: Path) -> None:
        """review-fix N7: if pytest-cov fails to emit coverage.xml, fail loudly (don't diff-cover a stale file)."""
        missing = tmp_path / "coverage.xml"  # never created
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "COVERAGE_XML", missing),
            patch.object(quality_gate, "_build_testmon_cmd", return_value=["pytest"]),
            patch.object(quality_gate, "_stream_pytest", return_value={"name": "pytest", "passed": True}),
            patch.object(quality_gate, "_run") as mock_run,
        ):
            assert quality_gate.check_impacted(_changed()) == 1
        mock_run.assert_not_called()  # diff-cover never runs without a coverage report

    def test_pass_returns_0(self, tmp_path: Path) -> None:
        xml = tmp_path / "coverage.xml"

        def _emit_xml(*_a: object, **_k: object) -> dict:
            xml.write_text("<coverage/>")  # fresh report, written AFTER the SF1 pre-delete
            return {"name": "pytest", "passed": True}

        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_ensure_testmon_db_safe") as mock_safe,
            patch.object(quality_gate, "COVERAGE_XML", xml),
            patch.object(quality_gate, "_build_testmon_cmd", return_value=["pytest"]),
            patch.object(quality_gate, "_stream_pytest", side_effect=_emit_xml),
            patch.object(quality_gate, "_run", return_value=_cp(0, stdout="Coverage: 100%")) as mock_run,
        ):
            assert quality_gate.check_impacted(_changed()) == 0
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
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "COVERAGE_XML", xml),
            patch.object(quality_gate, "_build_testmon_cmd", return_value=["pytest"]),
            # pytest runs but does NOT (re)write coverage.xml this time.
            patch.object(quality_gate, "_stream_pytest", return_value={"name": "pytest", "passed": True}),
            patch.object(quality_gate, "_run") as mock_run,
        ):
            assert quality_gate.check_impacted(_changed()) == 1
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
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "TESTMON_DATA", absent_db),
            patch.object(quality_gate, "COVERAGE_XML", xml),
            patch.object(quality_gate, "_reset_coverage_data") as mock_reset,
            patch.object(quality_gate, "_build_testmon_cmd", return_value=["pytest"]),
            patch.object(quality_gate, "_stream_pytest", side_effect=_emit_xml),
            patch.object(quality_gate, "_run", return_value=_cp(0, stdout="Coverage: 100%")),
        ):
            assert quality_gate.check_impacted(_changed()) == 0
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
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "TESTMON_DATA", present_db),
            patch.object(quality_gate, "COVERAGE_XML", xml),
            patch.object(quality_gate, "_reset_coverage_data") as mock_reset,
            patch.object(quality_gate, "_build_testmon_cmd", return_value=["pytest"]),
            patch.object(quality_gate, "_stream_pytest", side_effect=_emit_xml),
            patch.object(quality_gate, "_run", return_value=_cp(0, stdout="Coverage: 100%")),
        ):
            assert quality_gate.check_impacted(_changed()) == 0
        mock_reset.assert_not_called()


class TestImpactedNonPyEarlyExit:
    """QS-290 (S-4, AC1/AC3/AC4): a non-`.py` `--impacted` run does no work.

    testmon fingerprints AST blocks in `.py` files only — verified with a
    positive control: editing a page of `docs/project/`, the very file a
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
            patch.object(
                quality_gate, "_run_impacted_pass", return_value=(quality_gate._IMPACTED_PASS, True)
            ) as mock_pass,
            patch.object(quality_gate, "_stream_pytest") as mock_stream,
            patch.object(quality_gate, "_run") as mock_run,
        ):
            assert quality_gate.check_impacted(_changed(["docs/project/rules.md", "CLAUDE.md"])) == 0
        mock_pass.assert_not_called()  # no pass
        mock_stream.assert_not_called()  # no pytest
        mock_run.assert_not_called()  # no diff-cover, no git at all
        err = capsys.readouterr().err
        assert "no Python files changed" in err, err

    def test_no_command_on_the_exit_path(self) -> None:
        """AC3: the exit spawns nothing, git included."""
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "_run", return_value=_cp(0)) as mock_run,
            patch.object(quality_gate, "_stream_pytest"),
        ):
            assert quality_gate.check_impacted(_changed(["docs/a.md"])) == 0
        mock_run.assert_not_called()

    def test_empty_change_set_also_exits(self) -> None:
        """Nothing changed at all → diff-cover has nothing to score → vacuous."""
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(
                quality_gate, "_run_impacted_pass", return_value=(quality_gate._IMPACTED_PASS, True)
            ) as mock_pass,
        ):
            assert quality_gate.check_impacted(_changed([])) == 0
        mock_pass.assert_not_called()

    def test_unknown_paths_do_not_exit(self) -> None:
        """`None` (a git failure) must fall through to the full pipeline."""
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(
                quality_gate, "_run_impacted_pass", return_value=(quality_gate._IMPACTED_PASS, True)
            ) as mock_pass,
        ):
            assert quality_gate.check_impacted(_changed(None)) == 0
        mock_pass.assert_called_once()  # past the early exit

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
            patch.object(
                quality_gate, "_run_impacted_pass", return_value=(quality_gate._IMPACTED_PASS, True)
            ) as mock_pass,
        ):
            assert quality_gate.check_impacted(_changed(["docs/a.md"])) == 0
        mock_pass.assert_called_once()  # past the early exit

    def test_primary_alone_still_early_exits(self, tmp_path: Path) -> None:
        """Negative half: no sidecars → warm → the fast path survives."""
        db = tmp_path / ".testmondata"
        _testmon_db(db)
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "TESTMON_DATA", db),
            patch.object(
                quality_gate, "_run_impacted_pass", return_value=(quality_gate._IMPACTED_PASS, True)
            ) as mock_pass,
        ):
            assert quality_gate.check_impacted(_changed(["docs/a.md"])) == 0
        mock_pass.assert_not_called()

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
            patch.object(
                quality_gate, "_run_impacted_pass", return_value=(quality_gate._IMPACTED_PASS, True)
            ) as mock_pass,
        ):
            assert quality_gate.check_impacted(_changed(["docs/a.md"])) == 0
        mock_pass.assert_called_once()  # past the early exit

    def test_empty_baseline_does_not_early_exit(self, tmp_path: Path) -> None:
        """A present-but-zero-length `.testmondata` is equally cold."""
        empty = tmp_path / ".testmondata"
        empty.write_bytes(b"")
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "TESTMON_DATA", empty),
            patch.object(
                quality_gate, "_run_impacted_pass", return_value=(quality_gate._IMPACTED_PASS, True)
            ) as mock_pass,
        ):
            assert quality_gate.check_impacted(_changed(["docs/a.md"])) == 0
        mock_pass.assert_called_once()  # past the early exit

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
            patch.object(
                quality_gate, "_run_impacted_pass", return_value=(quality_gate._IMPACTED_PASS, True)
            ) as mock_pass,
        ):
            assert quality_gate.check_impacted(_changed(["docs/a.md"])) == 0
        mock_pass.assert_called_once()  # past the early exit
        assert not db.exists(), "the corrupt baseline must have been purged"

    def test_a_baseline_with_harness_rows_only_does_not_early_exit(self, tmp_path: Path) -> None:
        """QS-547 AC-5 (e): no product rows → no product baseline → the doc-only change takes no early exit."""
        db = _testmon_db(tmp_path / ".testmondata", envs=("harness",))
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "TESTMON_DATA", db),
            patch.object(
                quality_gate, "_run_impacted_pass", return_value=(quality_gate._IMPACTED_PASS, True)
            ) as mock_pass,
        ):
            assert quality_gate.check_impacted(_changed(["docs/a.md"])) == 0
        mock_pass.assert_called_once()

    def test_warm_baseline_still_early_exits(self, tmp_path: Path) -> None:
        """The negative half: the fast path must NOT be silently disabled."""
        warm = tmp_path / ".testmondata"
        _testmon_db(warm, envs=("default", "harness"))
        with (
            patch.object(quality_gate, "_impacted_tooling_available", return_value=True),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "TESTMON_DATA", warm),
            patch.object(
                quality_gate, "_run_impacted_pass", return_value=(quality_gate._IMPACTED_PASS, True)
            ) as mock_pass,
            patch.object(quality_gate, "_stream_pytest") as mock_stream,
        ):
            assert quality_gate.check_impacted(_changed(["docs/a.md"])) == 0
        mock_pass.assert_not_called()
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
            patch.object(
                quality_gate, "_run_impacted_pass", return_value=(quality_gate._IMPACTED_PASS, True)
            ) as mock_pass,
        ):
            assert quality_gate.check_impacted(_changed(["docs/a.md"])) == 0
        mock_pass.assert_called_once()  # past the early exit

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
            patch.object(quality_gate, "_check_impacted_tail", return_value=0) as mock_seam,
        ):
            manager.attach_mock(mock_clean, "clean")
            manager.attach_mock(mock_safe, "safe")
            manager.attach_mock(mock_seam, "seam")
            assert quality_gate.check_impacted(_changed(["docs/a.md"])) == 0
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
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "TESTMON_DATA", tmp_path / ".testmondata"),
            patch.object(quality_gate, "_reset_coverage_data"),
            patch.object(quality_gate, "COVERAGE_XML", xml),
            patch.object(quality_gate, "_build_testmon_cmd", return_value=["pytest"]),
            patch.object(quality_gate.subprocess, "Popen", fake),
            patch.object(quality_gate, "_run", return_value=_cp(0, stdout="100%")),
        ):
            assert (
                quality_gate.check_impacted(_changed(["docs/a.md", "custom_components/quiet_solar/home_model/load.py"]))
                == 0
            )
        assert len(fake.calls) == 1, f"expected exactly the testmon pass, got {fake.calls!r}"
        assert not any("--collect-only" in c for c in fake.calls), fake.calls


class TestCheck:
    """`--check`: the CI-mirrored checks that run no test, on the change sets that can move their verdict (QS-371), or
    all of them when the change set is unknown."""

    TOOLS = ["ruff_format", "ruff_lint", "mypy"]
    ALL = ["ruff_format", "ruff_lint", "mypy", "translations"]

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
            (["scripts/quality_gate.py"], TOOLS),
            (["custom_components/quiet_solar/strings.json"], ["translations"]),
            (["custom_components/quiet_solar/translations/en.json"], ["translations"]),
            (["scripts/strings_from_homeassistant.json"], ["translations"]),
            (["scripts/generate_translations.py"], ALL),
            (["scripts/generate-translations.sh"], ["translations"]),
            (["docs/x.md"], []),
            (["scripts/foo.py"], TOOLS),
            (["tests/test_x.py"], []),
            # The submodule: the one path git reports for it.
            (["SPHarness"], []),
            # QS-483: the factory's Python files, and what moves their verdict.
            (["tests/test_quality_gate.py"], TOOLS),
            (["tests/__init__.py"], TOOLS),
            (["scripts/__init__.py"], TOOLS),
            (["tests/ruff.toml"], TOOLS),
            (["scripts/pyproject.toml"], TOOLS),
            # QS-483 review F-002: ruff lints notebooks by default.
            (["scripts/nb.ipynb"], TOOLS),
            (["docs/x.ipynb"], []),
            # QS-483 review F-001: a root module can shadow a script module that
            # this file imports by bare name (`import quality_gate`) for mypy.
            (["quality_gate.py"], TOOLS),
            (["ci_reconcile_shards.pyi"], TOOLS),
            (["utils/x.py"], []),
            (["custom_components/quiet_solar/ui/resources/x.js"], []),
            ([], []),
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
            "other-scripts-py",
            "tests",
            "harness-submodule",
            "gate-tests-py",
            "tests-parent-init",
            "scripts-parent-init",
            "tests-ruff-toml",
            "scripts-pyproject",
            "factory-notebook",
            "docs-notebook",
            "root-py",
            "root-pyi",
            "root-dir-py",
            "ui-asset",
            "empty",
            "py-and-strings-ordered",
        ],
    )
    def test_trigger_table(self, paths: list[str], expected: list[str]) -> None:
        """AC6 / AC7 / AC8."""
        assert quality_gate._cheap_gate_names(paths) == expected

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
        probe = tmp_path / "tests" / "probe.py"
        probe.parent.mkdir(parents=True)
        # Third-party `models` and `pytest` share a block; `tests` is
        # first-party whatever the disk holds.
        probe.write_text("import os\n\nimport models\nimport pytest\n\nimport tests\n")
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
            assert quality_gate._cheap_checks(paths) == []
        mock_par.assert_not_called()
        assert "[cheap-checks] SKIP (" in capsys.readouterr().err

    def test_only_selected_gates_run(self, capsys: pytest.CaptureFixture[str]) -> None:
        with self._checks() as mocks:
            assert quality_gate._cheap_checks(["pyproject.toml"]) == []
        mocks["ruff_format"].assert_called_once_with()
        mocks["ruff_lint"].assert_called_once_with()
        mocks["mypy"].assert_called_once_with()
        mocks["translations"].assert_not_called()
        assert "[cheap-checks] PASS" in capsys.readouterr().err

    def test_translations_only_change_set(self) -> None:
        with self._checks() as mocks:
            assert quality_gate._cheap_checks(["custom_components/quiet_solar/strings.json"]) == []
        mocks["translations"].assert_called_once_with()
        for name in self.TOOLS:
            mocks[name].assert_not_called()

    def test_failure_detail_and_stderr_each_line_prefixed_with_hint(self, capsys: pytest.CaptureFixture[str]) -> None:
        """AC1 / AC10: multi-line tool output is split so every line carries
        the gate prefix; the reproduce/fix command follows."""
        bad = self._res("ruff_format", False, detail="Would reformat: a.py\nWould reformat: b.py", stderr="warn: x")
        with self._checks(ruff_format=bad):
            assert quality_gate._cheap_checks(["pyproject.toml"]) == ["ruff_format"]
        err = capsys.readouterr().err
        assert "[ruff_format] Would reformat: a.py" in err
        assert "[ruff_format] Would reformat: b.py" in err
        assert "[ruff_format] warn: x" in err
        assert (
            "[ruff_format] fix: venv/bin/ruff format custom_components/quiet_solar/ scripts/ tests/test_quality_gate.py\n"
            in err
        )
        assert "[cheap-checks] FAIL (ruff_format)" in err

    def test_stderr_only_failure_is_shown(self, capsys: pytest.CaptureFixture[str]) -> None:
        """AC10: a tool that fails with stdout empty (broken config, rc 127)
        still prints a reason."""
        bad = self._res("mypy", False, detail="", stderr="pyproject.toml: invalid")
        with self._checks(mypy=bad):
            assert quality_gate._cheap_checks(["pyproject.toml"]) == ["mypy"]
        err = capsys.readouterr().err
        assert "[mypy] pyproject.toml: invalid" in err
        assert (
            "[mypy] rerun: venv/bin/python -m mypy custom_components/quiet_solar/ scripts/ tests/test_quality_gate.py\n"
            in err
        )

    def test_synthesized_exception_prints_its_stderr(self, capsys: pytest.CaptureFixture[str]) -> None:
        with self._checks(ruff_lint=RuntimeError("boom")):
            assert quality_gate._cheap_checks(["pyproject.toml"]) == ["ruff_lint"]
        err = capsys.readouterr().err
        assert "[ruff_lint] <exception>: boom" in err
        assert (
            "[ruff_lint] rerun: venv/bin/ruff check custom_components/quiet_solar/ scripts/ tests/test_quality_gate.py (add --fix to auto-fix)\n"
            in err
        )

    def test_translations_failure_prints_detail_and_no_hint(self, capsys: pytest.CaptureFixture[str]) -> None:
        bad = {"name": "translations", "passed": False, "detail": "en.json was outdated"}
        with self._checks(translations=bad):
            assert quality_gate._cheap_checks(["custom_components/quiet_solar/strings.json"]) == ["translations"]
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
            assert quality_gate._cheap_checks(["x.py"]) == ["ruff_format", "mypy", "translations"]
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

    # --- `check` itself ---

    @pytest.mark.parametrize(
        ("failing", "expected", "hints"),
        [
            (["ruff_format"], "ruff_format", ["fix: venv/bin/ruff format"]),
            (["ruff_lint"], "ruff_lint", ["rerun: venv/bin/ruff check"]),
            (["mypy"], "mypy", ["rerun: venv/bin/python -m mypy"]),
            (["translations"], "translations", []),
            (["mypy", "ruff_format"], "ruff_format, mypy", ["fix: venv/bin/ruff format", "-m mypy"]),
        ],
        ids=["format", "lint", "mypy", "translations", "two-ordered"],
    )
    def test_a_failure_on_known_paths(
        self, failing: list[str], expected: str, hints: list[str], capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Exit 1, each failing check's output, then the verdict on the LAST line."""
        paths = ["custom_components/quiet_solar/const.py", "custom_components/quiet_solar/strings.json"]
        bad = {name: self._res(name, False, detail=f"{name} line 1\n{name} line 2") for name in failing}
        with self._checks(**bad), patch.object(quality_gate, "_run", return_value=_cp(0)):
            assert quality_gate.check(paths) == 1
        err = capsys.readouterr().err
        for name in bad:
            assert f"[{name}] {name} line 1" in err
            assert f"[{name}] {name} line 2" in err
        for hint in hints:
            assert hint in err
        assert err.splitlines()[-1] == f"[cheap-checks] FAIL ({expected})"

    def test_known_paths_run_what_they_call_for(self) -> None:
        with self._checks() as mocks, patch.object(quality_gate, "_step", side_effect=AssertionError("captured")):
            assert quality_gate.check(["pyproject.toml"]) == 0
            assert quality_gate.check([]) == 0
        assert [name for name, mock in mocks.items() if mock.called] == self.TOOLS

    @staticmethod
    def _unknown(**codes: int) -> tuple[int, list[str]]:
        """`check(None)`, each job exiting with its code; what ran."""
        ran: list[str] = []

        def job(name: str) -> Any:
            def run() -> int:
                ran.append(name)
                return codes.get(name, 0)

            return run

        with (
            patch.object(quality_gate, "ci_lint", job("lint")),
            patch.object(quality_gate, "ci_typecheck", job("typecheck")),
            patch.object(quality_gate, "ci_translations", job("translations")),
            patch.object(quality_gate, "_run", return_value=_cp(0)),
        ):
            return quality_gate.check(None), ran

    def test_unknown_paths_run_everything_whole(self, capsys: pytest.CaptureFixture[str]) -> None:
        """What CI's jobs run, their output not cut (QS-616 D18); one failure does not stop the next."""
        assert self._unknown() == (0, ["lint", "typecheck", "translations"])
        assert capsys.readouterr().out == "All checks passed.\n"
        assert self._unknown(lint=5, translations=1) == (1, ["lint", "typecheck", "translations"])
        assert capsys.readouterr().out == "FAILED checks: lint, translations\n"

    @pytest.mark.parametrize("known", [False, True], ids=["unknown-paths", "known-paths"])
    @pytest.mark.parametrize(
        ("failing", "missing", "code"),
        [
            (["mypy"], ["mypy"], 2),
            (["mypy", "ruff_lint"], ["mypy", "ruff"], 2),
            (["ruff_lint"], ["mypy"], 1),
            (["mypy", "ruff_lint"], ["mypy"], 1),
            (["translations"], ["mypy", "ruff"], 1),
            (["mypy", "translations"], ["mypy"], 1),
        ],
    )
    def test_exit_2_only_when_every_failed_check_lacks_its_tool(
        self, known: bool, failing: list[str], missing: list[str], code: int, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A check that ran and failed is always 1, whatever else is missing (review F-001)."""
        bad = {name: self._res(name, False) for name in failing}
        paths = ["pyproject.toml", "custom_components/quiet_solar/strings.json"] if known else None
        with (
            self._checks(**bad),
            patch.object(quality_gate, "_step", _Steps(dict.fromkeys(failing, 1))),
            patch.object(quality_gate, "_importable", side_effect=lambda *names: not set(names) & set(missing)),
        ):
            assert quality_gate.check(paths) == code
        assert ("not all importable" in capsys.readouterr().err) is (code == 2)


class TestChangeSet:
    """`SPH_BASE` and `SPH_CHANGED_FILES`: read once, taken out of the environment, both or nothing (QS-616)."""

    @staticmethod
    def _hand(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: bytes) -> None:
        listing = tmp_path / "changed"
        listing.write_bytes(content)
        monkeypatch.setenv("SPH_BASE", "abc123")
        monkeypatch.setenv("SPH_CHANGED_FILES", str(listing))

    @pytest.mark.parametrize(
        ("content", "paths"),
        [
            (b"", []),
            (b"a b.py\ndocs/x.md\n", ["a b.py", "docs/x.md"]),
            ("é\u2028x.py\nform\x0cfeed.py\r\n".encode(), ["é\u2028x.py", "form\x0cfeed.py\r"]),
        ],
        ids=["nothing-changed", "two", "odd-characters"],
    )
    def test_what_it_holds(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: bytes, paths: list[str]
    ) -> None:
        self._hand(monkeypatch, tmp_path, content)
        assert quality_gate._take_change_set() == ("abc123", paths)
        assert "SPH_BASE" not in os.environ and "SPH_CHANGED_FILES" not in os.environ

    @pytest.mark.parametrize("missing", ["SPH_BASE", "SPH_CHANGED_FILES"])
    def test_one_without_the_other_says_nothing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, missing: str
    ) -> None:
        self._hand(monkeypatch, tmp_path, b"a.py\n")
        monkeypatch.delenv(missing)
        assert quality_gate._take_change_set() == (None, None)
        assert "SPH_BASE" not in os.environ and "SPH_CHANGED_FILES" not in os.environ

    @pytest.mark.parametrize("content", [b"\xff\xfe\n", None], ids=["not-utf-8", "gone"])
    def test_a_file_that_cannot_be_read_says_nothing(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        content: bytes | None,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        self._hand(monkeypatch, tmp_path, content or b"")
        if content is None:
            (tmp_path / "changed").unlink()
        assert quality_gate._take_change_set() == (None, None)
        assert "everything counts as changed" in capsys.readouterr().err

    @pytest.mark.parametrize("argv", ["--check", "--impacted"])
    def test_the_cli_hands_it_over(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argv: str) -> None:
        self._hand(monkeypatch, tmp_path, b"a.py\n")
        with (
            patch("sys.argv", ["quality_gate.py", argv]),
            patch.object(quality_gate, "check", return_value=1) as check,
            patch.object(quality_gate, "check_impacted", return_value=1) as impacted,
            pytest.raises(SystemExit) as exc,
        ):
            quality_gate.main()
        assert exc.value.code == 1
        assert (check.call_args_list, impacted.call_args_list) == (
            ([((["a.py"],),)], []) if argv == "--check" else ([], [((("abc123", ["a.py"]),),)])
        )

    @pytest.mark.parametrize(
        ("handed", "pr_base", "reachable", "expected", "asked"),
        [
            ("abc123", "trunk", True, "abc123", None),
            (None, "", True, "origin/main", "origin/main"),
            (None, "trunk", True, "origin/trunk", "origin/trunk"),
            (None, "", False, None, "origin/main"),
        ],
        ids=["handed", "main", "ci-pr", "none"],
    )
    def test_the_base(
        self,
        monkeypatch: pytest.MonkeyPatch,
        handed: str | None,
        pr_base: str,
        reachable: bool,
        expected: str | None,
        asked: str | None,
    ) -> None:
        monkeypatch.setenv("GITHUB_BASE_REF", pr_base)
        with patch.object(quality_gate, "_run", return_value=_cp(0 if reachable else 1)) as run:
            assert quality_gate._diff_base(handed) == expected
        assert [call.args[0] for call in run.call_args_list] == (
            [["git", "merge-base", asked, "HEAD"]] if asked else []
        )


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
            patch.object(quality_gate, "TESTMON_DATA", db),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "_rebuild_testmon_baseline") as mock_rebuild,
            patch.object(quality_gate, "_run_impacted_pass", mock_pass),
        ):
            rc = quality_gate.check_impacted(_changed())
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
            assert quality_gate.check_impacted(_changed()) == 1  # must not raise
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
            assert quality_gate.check_impacted(_changed()) == 1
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
            assert quality_gate.check_impacted(_changed()) == 1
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
            patch.object(quality_gate, "TESTMON_DATA", db),
            patch.object(quality_gate, "_clean_orphan_cov_shards"),
            patch.object(quality_gate, "_ensure_testmon_db_safe"),
            patch.object(quality_gate, "_rebuild_testmon_baseline"),
            patch.object(quality_gate, "_run_impacted_pass", side_effect=[(v, False) for v in verdicts]),
            patch.object(quality_gate, "_gate_journal", return_value=journal),
        ):
            rc = quality_gate.check_impacted(_changed())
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
        with (
            patch.object(quality_gate, "_testmon_available", return_value=True),
            patch.object(quality_gate, "_build_seed_testmon_cmd", return_value=["SEED_CMD"]),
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
        assert (marker["state"], marker["returncode"]) == ("ok", rc)
        assert "finished" in marker and "started" in marker and "pid" not in marker
        # QS-590 AC-8: the seed runs the product's tests alone.
        assert not [key for key in marker if key.startswith("harness")]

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
        assert cmd[:6] == [quality_gate.VENV_PYTHON, "-m", "pytest", "--testmon", _IGNORE_HARNESS, "-q"]
        assert cmd[cmd.index("-n") + 1] == "auto"

    def test_seed_cmd_serial_without_xdist(self) -> None:
        with patch.object(quality_gate, "_pytest_workers", return_value=None):
            cmd = quality_gate._build_seed_testmon_cmd()
        assert cmd == [quality_gate.VENV_PYTHON, "-m", "pytest", "--testmon", _IGNORE_HARNESS, "-q"]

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
        (baseline_dir / f"{quality_gate.SEED_SIDE.name}-shm").write_bytes(b"")
        quality_gate.SEED_STATUS.write_text(json.dumps({"state": "running", "token": "me"}))
        assert quality_gate._finish_seed("me", None, returncode=0) is True
        assert _db_note(current) == "new"
        assert sorted(p.name for p in baseline_dir.glob(".testmondata.next*")) == []
        marker = json.loads(quality_gate.SEED_STATUS.read_text())
        assert isinstance(marker.pop("finished"), float)
        assert marker == {"state": "ok", "token": "me", "returncode": 0}

    def test_owner_with_a_problem_drops_the_side_file(self, baseline_dir: Path) -> None:
        current = _testmon_db(baseline_dir / ".testmondata", note="old")
        _testmon_db(quality_gate.SEED_SIDE, note="new")
        quality_gate.SEED_STATUS.write_text(json.dumps({"state": "running", "token": "me"}))
        assert quality_gate._finish_seed("me", "pytest exited 3", returncode=3) is False
        assert _db_note(current) == "old"
        assert not quality_gate.SEED_SIDE.exists()
        marker = json.loads(quality_gate.SEED_STATUS.read_text())
        assert isinstance(marker.pop("finished"), float)
        assert marker == {"state": "incomplete", "token": "me", "problem": "pytest exited 3", "returncode": 3}

    @pytest.mark.parametrize("marker", [{"state": "running", "token": "winner"}, None], ids=["foreign", "missing"])
    def test_non_owner_touches_nothing(self, baseline_dir: Path, marker: dict | None) -> None:
        current = _testmon_db(baseline_dir / ".testmondata", note="old")
        _testmon_db(quality_gate.SEED_SIDE, note="the winner's")
        if marker is not None:
            quality_gate.SEED_STATUS.write_text(json.dumps(marker))
        assert quality_gate._finish_seed("me", None, returncode=0) is False
        assert _db_note(current) == "old"
        assert _db_note(quality_gate.SEED_SIDE) == "the winner's"
        assert (json.loads(quality_gate.SEED_STATUS.read_text()) if marker else None) == marker

    def test_without_the_lock_nothing_is_installed(self, baseline_dir: Path) -> None:
        current = _testmon_db(baseline_dir / ".testmondata", note="old")
        _testmon_db(quality_gate.SEED_SIDE, note="new")
        quality_gate.SEED_STATUS.write_text(json.dumps({"state": "running", "token": "me"}))
        with patch.object(quality_gate, "_seed_lock", _fake_lock_factory(False)):
            assert quality_gate._finish_seed("me", None) is False
        assert _db_note(current) == "old"
        assert json.loads(quality_gate.SEED_STATUS.read_text())["problem"] == "the seed lock is held"

    def test_a_failed_swap_is_a_problem(self, baseline_dir: Path) -> None:
        current = _testmon_db(baseline_dir / ".testmondata", note="old")
        _testmon_db(quality_gate.SEED_SIDE, note="new")
        quality_gate.SEED_STATUS.write_text(json.dumps({"state": "running", "token": "me"}))
        with patch.object(quality_gate, "_install_baseline", side_effect=OSError("read-only file system")):
            assert quality_gate._finish_seed("me", None) is False
        assert _db_note(current) == "old"
        assert "read-only file system" in json.loads(quality_gate.SEED_STATUS.read_text())["problem"]

    def test_a_baseline_with_harness_rows_is_installed(self, baseline_dir: Path) -> None:
        """QS-590 D13: rows of the harness's former environment are neither needed nor refused."""
        current = _testmon_db(baseline_dir / ".testmondata", note="old")
        _testmon_db(quality_gate.SEED_SIDE, note="both", envs=("default", "harness"))
        quality_gate.SEED_STATUS.write_text(json.dumps({"state": "running", "token": "me"}))
        assert quality_gate._finish_seed("me", None) is True
        assert _db_note(current) == "both"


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
            patch.object(quality_gate, "full_suite") as mock_full,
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

    @pytest.mark.parametrize("exit_code", [0, 1, 2], ids=["pass", "fail", "tooling"])
    def test_impacted_exits_with_check_impacted_code(self, exit_code: int) -> None:
        with (
            patch("sys.argv", ["quality_gate.py", "--impacted"]),
            patch.object(quality_gate, "check_impacted", return_value=exit_code) as mock_check,
            pytest.raises(SystemExit) as exc,
        ):
            quality_gate.main()
        assert exc.value.code == exit_code
        mock_check.assert_called_once_with((None, None))

    def test_impacted_mutex_exits_2(self, capsys: pytest.CaptureFixture[str]) -> None:
        with (
            patch("sys.argv", ["quality_gate.py", "--impacted", "--quick", "tests/test_x.py"]),
            pytest.raises(SystemExit) as exc,
        ):
            quality_gate.main()
        assert exc.value.code == 2
        assert "you cannot combine --quick with --impacted" in capsys.readouterr().err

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
        assert f"you cannot combine {conflict[0]} with --seed-testmon" in capsys.readouterr().err
        # The conflicting request must NOT silently execute either mode.
        mock_seed.assert_not_called()
        mock_impacted.assert_not_called()

    @pytest.mark.parametrize("seed_code", [0, 3], ids=["ok", "tooling-missing"])
    def test_seed_testmon_cli_passthrough(self, seed_code: int) -> None:
        with (
            patch("sys.argv", ["quality_gate.py", "--seed-testmon"]),
            patch.object(quality_gate, "seed_testmon", return_value=seed_code) as mock_seed,
            patch.object(quality_gate, "full_suite") as mock_scope,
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
        gate = _copy_gate(repo)
        (repo / "pkg").mkdir()
        (repo / "tests").mkdir()
        (repo / "pkg" / "__init__.py").write_text("")
        (repo / "pkg" / "calc.py").write_text("def add(a, b):\n    return a + b\n")
        (repo / "tests" / "test_calc.py").write_text(
            "from pkg.calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n"
        )
        # QS-590 AC-8: a harness test, which the seed leaves out; the root pytest.ini puts the data at the root.
        (repo / "pytest.ini").write_text("[pytest]\n")
        (repo / "SPHarness" / "tests").mkdir(parents=True)
        (repo / "SPHarness" / "tests" / "test_h.py").write_text(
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
            [sys.executable, str(gate), "--seed-testmon"],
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
        assert rows == [("default", 2)]
        assert sorted(p.name for p in repo.glob(".testmondata*")) == [
            ".testmondata",
            ".testmondata.seed-status",
            ".testmondata.seed-status.lock",
        ]
        marker = json.loads((repo / ".testmondata.seed-status").read_text())
        assert (marker["state"], marker["returncode"]) == ("ok", 0)
        assert not [key for key in marker if key.startswith("harness")]
        # Right after the seed, with no change, the product pass selects 0 tests.
        assert _selected_count(_run_testmon(repo, _IGNORE_HARNESS)) == 0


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


# --- The dumb path: `--ci <job>`, `--test-all` ---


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
    def test_lint_covers_product_and_factory_and_runs_both_commands(self) -> None:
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
            "tests/test_quality_gate.py",
        ]

    def test_every_factory_python_file_is_a_lint_target(self) -> None:
        """QS-483 D7: no factory Python file escapes ruff and mypy, and every
        `LINT_TARGETS` entry names tracked Python files (a missing path, or a
        directory with no `.py`, would make the tools fail). Factory: every
        Python file outside the product, its tests and `utils/` (a developer's
        tools, linted nowhere), and these tests."""
        # `-z`: a non-ASCII path is not C-quoted.
        out = subprocess.run(
            ["git", "ls-files", "-z", "--", "*.py", "*.pyi"],
            cwd=quality_gate.REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        listed = [f for f in out.split("\0") if f]
        assert listed
        factory = [f for f in listed if not f.startswith(("custom_components/", "tests/", "utils/"))]
        unchecked = [f for f in [*factory, "tests/test_quality_gate.py"] if not quality_gate._in_lint_targets(f)]
        assert unchecked == []
        for entry in quality_gate.LINT_TARGETS:
            if entry.endswith("/"):
                assert any(f.startswith(entry) for f in listed), entry
            else:
                assert entry in listed, entry

    def test_check_and_ci_run_the_same_lint_and_type_commands(self) -> None:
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
        assert cmd[cmd.index("--splitting-algorithm") + 1] == "least_duration"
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
        assert reconcile[1] == str(SCRIPTS_DIR / "ci_reconcile_shards.py")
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


class TestTestAll:
    @pytest.mark.parametrize(("importable", "code"), [(True, 1), (False, 2)], ids=["red", "missing-tool"])
    def test_a_red_suite_says_how_to_rerun(
        self, importable: bool, code: int, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Always 1, whatever pytest's own code; 2 when a tool is missing: nothing was tested."""
        with (
            patch.object(quality_gate, "_step", _Steps({"tests": 5})),
            patch.object(quality_gate, "_run", return_value=_cp(0 if importable else 1)),
        ):
            assert quality_gate.full_suite() == code
        assert "[tests] rerun: bash scripts/project/verify.sh test" in capsys.readouterr().out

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

    def test_test_all_is_the_whole_suite(self) -> None:
        with patch.object(quality_gate, "full_suite", return_value=1) as full:
            assert self._main("--test-all") == 1
        full.assert_called_once_with()

    @pytest.mark.parametrize(
        ("job", "function"),
        [("lint", "ci_lint"), ("typecheck", "ci_typecheck")],
    )
    def test_jobs_without_arguments(self, job: str, function: str) -> None:
        with patch.object(quality_gate, function, return_value=4) as fn, patch.object(quality_gate, "check") as full:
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

    @pytest.mark.parametrize(
        "argv",
        [
            [],
            ["--check", "--impacted"],
            ["--check", "--test-all"],
            ["--test-all", "--quick", "tests"],
            ["--ci", "lint", "--check"],
            ["--ci", "shard"],
            ["--ci", "shard", "--shard", "0"],
            ["--ci", "shard", "--shard", "5"],
            ["--ci", "lint", "--shard", "1"],
            ["--ci", "lint", "--artifacts", "x"],
            ["--ci", "nope"],
            ["--ci", "doc-drift"],
            ["--ci", "harness"],
            ["--ci", "lint", "--impacted"],
            ["--ci", "lint", "--quick", "SPHarness/tests"],
            ["--ci", "lint", "--seed-testmon"],
            ["--ci", "lint", "--after-merge", "x"],
            ["--after-merge", "x", "--impacted"],
            ["--after-merge", "x", "--quick", "SPHarness/tests"],
            ["--after-merge", "x", "--seed-testmon"],
            ["--after-merge", "x", "--adopt-testmon", "y"],
            ["--lane-check"],
            ["--ci", "lint", "--branch", "x"],
            ["--shard", "1"],
            ["--artifacts", "x"],
        ],
        ids=lambda argv: " ".join(argv) or "no-mode",
    )
    def test_usage_errors_exit_2(self, argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
        with patch.object(quality_gate, "full_suite") as full, patch.object(quality_gate, "run_ci_job") as job:
            assert self._main(*argv) == 2
        full.assert_not_called()
        job.assert_not_called()
        capsys.readouterr()

    def test_tools_run_under_the_launching_interpreter_where_there_is_no_venv(self, tmp_path: Path) -> None:
        """A CI runner has no `venv/`: the tools are the ones installed for the interpreter running the gate."""
        scripts = _copy_gate(tmp_path).parent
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
    """What `--impacted` runs outright (QS-590: no harness test module among them)."""

    GATE = "tests/test_quality_gate.py"
    UI = "tests/test_dashboard_rendering.py"

    @pytest.mark.parametrize(
        ("paths", "expected"),
        [
            # The submodule: the one path git reports for it.
            (["SPHarness"], []),
            ([".claude/commands/sph-implement-task.md"], []),
            (["docs/product/concepts/charger-budgeting.md"], []),
            ([".sph/settings.json"], []),
            # QS-580: the gate is outside the harness's scripts.
            (["scripts/quality_gate.py"], [GATE]),
            (["tests/test_quality_gate.py"], [GATE]),
            (["scripts/ci_reconcile_shards.py"], [GATE]),
            (["scripts/project/verify.sh"], [GATE]),
            (["scripts/brick-python.sh"], [GATE]),
            # What the gate's tests read: the release step, the workflows and the issue forms, the test settings, what
            # git ignores, and the files that must not name the gate.
            (["scripts/release-step.py"], [GATE]),
            (["pytest.ini"], [GATE]),
            (["pyproject.toml"], [GATE]),
            ([".gitignore"], [GATE]),
            ([".claude/settings.json"], [GATE]),
            (["AGENTS.md"], [GATE]),
            (["CLAUDE.md"], [GATE]),
            ([".github/workflows/pr-quality.yml"], [GATE]),
            ([".github/workflows/release.yml"], [GATE]),
            ([".github/ISSUE_TEMPLATE/bug-factory.yml"], [GATE]),
            (["SPHarness", "tests/test_quality_gate.py"], [GATE]),
            (["custom_components/quiet_solar/ui/quiet_solar_dashboard_template.yaml.j2"], [UI]),
            (["custom_components/quiet_solar/ui/resources/qs-car-card.js"], [UI]),
            # What testmon follows on its own, or what no test reads.
            (["scripts/generate_translations.py"], []),
            (["custom_components/quiet_solar/ui/dashboard.py"], []),
            (["custom_components/quiet_solar/home_model/load.py"], []),
            (["docs/stories/QS-12.story.md"], []),
            ([], []),
            (
                [
                    "scripts/quality_gate.py",
                    "docs/project/context.md",
                    "custom_components/quiet_solar/ui/a.j2",
                ],
                [GATE, UI],
            ),
            (None, [GATE, UI]),
        ],
        ids=lambda value: "+".join(value) if isinstance(value, list) and value else None,
    )
    def test_which_test_paths_a_change_set_calls_for(self, paths: list[str] | None, expected: list[str]) -> None:
        assert quality_gate._impacted_extra_test_paths(paths) == expected

    def test_nothing_runs_when_nothing_is_called_for(self) -> None:
        with patch.object(quality_gate, "check_pytest_files") as run:
            assert _REAL_IMPACTED_EXTRA_TESTS(["custom_components/quiet_solar/const.py"]) is True
        run.assert_not_called()

    def test_the_paths_run_without_coverage_and_pass(self, capsys: pytest.CaptureFixture[str]) -> None:
        with patch.object(quality_gate, "check_pytest_files", return_value={"name": "pytest", "passed": True}) as run:
            assert _REAL_IMPACTED_EXTRA_TESTS(["docs/project/context.md", "scripts/quality_gate.py"]) is True
        run.assert_called_once_with(["tests/test_quality_gate.py"])
        assert "[extra-tests] PASS" in capsys.readouterr().err

    def test_a_failure_is_reported_with_the_command_to_rerun(self, capsys: pytest.CaptureFixture[str]) -> None:
        failed = {"name": "pytest", "passed": False, "detail": f"FAILED {self.GATE}::test_y", "stderr": ""}
        with patch.object(quality_gate, "check_pytest_files", return_value=failed):
            assert _REAL_IMPACTED_EXTRA_TESTS(["scripts/quality_gate.py"]) is False
        err = capsys.readouterr().err
        assert f"[extra-tests] FAILED {self.GATE}::test_y" in err
        assert f"rerun: bash scripts/project/verify.sh test {self.GATE}" in err


def test_nothing_of_the_harness_is_left_in_the_seed() -> None:
    """QS-590 AC-8: the seed's harness step, its marker's report and the exit 4 are gone."""
    for name in ("_seed_harness", "_harness_seed_path", "_report_main_seed", "_main_checkout_seed_marker"):
        assert not hasattr(quality_gate, name), name
    assert "    4 = " not in (quality_gate.__doc__ or "")


class TestExtraTestsWiring:
    """The extra tests run before the tail, stop nothing, and fail the run after it (QS-371, QS-569)."""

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

    @pytest.mark.parametrize("tail_rc", [0, 1])
    @pytest.mark.parametrize("passed", [True, False], ids=["extra-pass", "extra-fail"])
    def test_verdict_matrix(self, tail_rc: int, passed: bool, capsys: pytest.CaptureFixture[str]) -> None:
        changes = _changed(["docs/project/context.md"])
        with (
            patch.object(quality_gate, "_impacted_extra_tests", return_value=passed) as extra,
            patch.object(quality_gate, "_check_impacted_tail", return_value=tail_rc) as tail,
        ):
            assert quality_gate.check_impacted(changes) == (tail_rc if passed else 1)
        extra.assert_called_once_with(changes.paths)
        tail.assert_called_once_with(changes, was_incremental=True)
        last = capsys.readouterr().err.splitlines()[-1:]
        if passed:
            assert last == []
        elif tail_rc == 0:
            assert last == ["[impacted] FAIL (the extra tests failed)"]
        else:
            assert last == ["[impacted] note: the extra tests also failed"]

    def _through_real_tail(self, changes: Any, *verdicts: tuple[str, bool]) -> tuple[int, MagicMock, MagicMock]:
        with (
            patch.object(quality_gate, "_impacted_extra_tests", return_value=False),
            patch.object(quality_gate, "_run", return_value=_cp(1)),
            patch.object(quality_gate, "_run_impacted_pass", side_effect=verdicts) as run_pass,
            patch.object(quality_gate, "_rebuild_testmon_baseline") as rebuild,
        ):
            return quality_gate.check_impacted(changes), run_pass, rebuild

    def test_real_tail_early_exit_becomes_1(self, capsys: pytest.CaptureFixture[str]) -> None:
        """The non-`.py` early exit prints its PASS line, yet the run exits 1 and ends on the extra tests' verdict."""
        rc, run_pass, _ = self._through_real_tail(_changed(["pyproject.toml"]))
        assert rc == 1
        run_pass.assert_not_called()
        err = capsys.readouterr().err
        assert "no Python files changed" in err
        assert err.splitlines()[-1] == "[impacted] FAIL (the extra tests failed)"

    @pytest.mark.parametrize("base", ["abc123", None], ids=["a-base", "no-base"])
    def test_real_tail_pass_becomes_1(self, base: str | None) -> None:
        rc, run_pass, _ = self._through_real_tail(_changed(base=base), (quality_gate._IMPACTED_PASS, False))
        assert rc == 1
        run_pass.assert_called_once_with(base)

    def test_real_tail_self_heal_retry_pass_becomes_1(self) -> None:
        rc, run_pass, rebuild = self._through_real_tail(
            _changed(),
            (quality_gate._IMPACTED_CHANGED_LINES_UNCOVERED, False),
            (quality_gate._IMPACTED_PASS, True),
        )
        assert rc == 1
        assert run_pass.call_count == 2
        rebuild.assert_called_once_with()


# --- QS-547: the harness's tests are left out of every run ---


_IGNORE_HARNESS = "--ignore=SPHarness/tests"


def _harness_paths(cmd: list[str]) -> list[str]:
    """The harness test paths named on a product command: `--ignore` does not apply to one (R6-7)."""
    return [arg for arg in cmd if not arg.startswith("-") and "SPHarness" in arg]


class TestHarnessLeftOut:
    """Every pytest command leaves the harness's tests out; their run is the harness's (QS-590, QS-616)."""

    @pytest.mark.parametrize("path", ["tests/test_x.py", "tests", ".", "SPHarness"])
    def test_named_paths_run_once_without_them(self, path: str) -> None:
        cmds: list[list[str]] = []

        def stream(cmd: list[str], total_tests: int | None = None) -> dict:
            cmds.append(cmd)
            return {"name": "pytest", "passed": True}

        with (
            patch.object(quality_gate, "_collect_test_count", return_value=3) as count,
            patch.object(quality_gate, "_stream_pytest", side_effect=stream),
        ):
            assert quality_gate.check_pytest_files([path])["passed"]
        target = str(quality_gate.REPO_ROOT / path)
        count.assert_called_once_with([target])
        [cmd] = cmds
        assert target in cmd and _IGNORE_HARNESS in cmd

    def test_the_collect_probe_ignores_the_harness(self) -> None:
        fake = _fake_popen(collect_stdout="3 tests collected\n")
        with patch.object(quality_gate.subprocess, "Popen", fake):
            assert quality_gate._collect_test_count(["/x/tests"]) == 3
        assert fake.calls[0][-2:] == ["/x/tests", _IGNORE_HARNESS]

    def test_the_stream_probe_counts_the_product_only(self) -> None:
        seen: list[list[str]] = []

        def count(targets: list[str]) -> int:
            seen.append(targets)
            return 3

        fake = _fake_popen(run_stdout="3 passed in 0.1s\n")
        with (
            patch.object(quality_gate, "_collect_test_count", side_effect=count),
            patch.object(quality_gate.subprocess, "Popen", fake),
        ):
            quality_gate._stream_pytest(["pytest"], total_tests=None)
        assert seen == [[str(quality_gate.TESTS_DIR)]]


class TestHarnessCiJob:
    """QS-582 AC-4: the harness tests are no CI job of the gate."""

    def test_the_gate_builds_no_harness_pytest_command(self) -> None:
        """The harness's runs are the harness's: no conftest cut-off and no testmon environment."""
        source = Path(quality_gate.__file__).read_text(encoding="utf-8")
        assert "--confcutdir" not in source
        assert "--testmon-env" not in source

    def test_harness_is_not_a_ci_job(self) -> None:
        assert quality_gate.CI_JOBS == ("lint", "typecheck", "shard", "aggregate")
        assert not hasattr(quality_gate, "ci_harness")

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
        assert not _harness_paths(cmd)


# --- QS-547 task 3, QS-590 D13: a baseline may hold rows of the harness's former environment ---


class TestTestmonEnvironments:
    """QS-590 D13: the product reads `default` rows; rows of `harness`, from an older seed, are neither read nor
    refused."""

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
        assert err.splitlines()[-len(_SUMMARY_IDS) - 2 :] == [
            *(f"[impacted] {line}" for line in _SUMMARY_IDS),
            "[impacted] rerun: bash scripts/project/verify.sh test <the failing ones>",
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
        assert capsys.readouterr().err.splitlines()[-4:] == [
            "[impacted] no tests ran in 0.01s",
            "[impacted] ImportError while loading conftest 'tests/conftest.py'.",
            "[impacted] rerun: bash scripts/project/verify.sh test <the failing ones>",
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
            (["tests/test_quality_gate.py", "tests/test_dashboard_rendering.py"], [""]),
        ],
        ids=["one", "two"],
    )
    def test_the_extra_tests(self, extra: list[str], labels: list[str], capsys: pytest.CaptureFixture[str]) -> None:
        with (
            self._run_files(_RED_STDOUT, 1),
            patch.object(quality_gate, "_impacted_extra_test_paths", return_value=extra),
        ):
            assert _REAL_IMPACTED_EXTRA_TESTS(["x.py"]) is False
        err = capsys.readouterr().err
        assert _LOG_LINE not in err
        ids = [f"[extra-tests] {label}{line}" for label in labels for line in _SUMMARY_IDS]
        assert err.splitlines()[-len(ids) - 2 :] == [
            *ids,
            f"[extra-tests] rerun: bash scripts/project/verify.sh test {' '.join(extra)}",
            "[extra-tests] FAIL",
        ]

    def test_quick(self, capsys: pytest.CaptureFixture[str]) -> None:
        with (
            self._run_files(_RED_STDOUT, 1),
            patch.object(quality_gate, "_failure_code", return_value=1),
            patch("sys.argv", ["quality_gate.py", "--quick", "tests/test_solver.py"]),
            pytest.raises(SystemExit) as exc,
        ):
            quality_gate.main()
        assert exc.value.code == 1
        out = capsys.readouterr().out
        assert _LOG_LINE not in out
        assert out.splitlines()[-len(_SUMMARY_IDS) - 3 :] == [
            *(f"         {line}" for line in _SUMMARY_IDS),
            "",
            "FAILED gates: pytest --quick (1 path(s))",
            "rerun: bash scripts/project/verify.sh test <the failing ones>",
        ]

    def test_a_passing_quick_prints_no_id(self, capsys: pytest.CaptureFixture[str]) -> None:
        with (
            self._run_files(_GREEN_STDOUT, 0),
            patch("sys.argv", ["quality_gate.py", "--quick", "tests/test_solver.py"]),
            pytest.raises(SystemExit) as exc,
        ):
            quality_gate.main()
        assert exc.value.code == 0
        assert "FAILED tests/" not in capsys.readouterr().out


# ---------------------------------------------------------------------------
# QS-580 AC-9 — `--after-merge`: main's baseline after the finish's merge
# ---------------------------------------------------------------------------


class TestAfterMerge:
    """The finish's former cases (`finish_task.py` before QS-580), on a main checkout and its task worktree."""

    @pytest.fixture
    def world(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
        """A main checkout and a worktree on the same tree, the worktree holding a baseline; the seed recorded."""
        gitconfig = tmp_path / "gitconfig"
        gitconfig.write_text("[user]\n\tname = t\n\temail = t@example.invalid\n", encoding="utf-8")
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(gitconfig))
        monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
        main = tmp_path / "main"
        main.mkdir()
        (main / "a.txt").write_text("a\n")
        for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "a"]):
            subprocess.run(["git", "-C", str(main), *args], check=True, capture_output=True)
        work = tmp_path / "wt"
        subprocess.run(["git", "-C", str(main), "worktree", "add", "-q", "-b", "task", str(work)], check=True)
        (work / ".testmondata").write_text("the worktree's baseline")
        launched: list[tuple[list[str], Path, Path]] = []
        monkeypatch.setattr(quality_gate, "REPO_ROOT", main)
        monkeypatch.setattr(quality_gate, "SEED_LOG", main / ".testmondata.seed.log")
        monkeypatch.setattr(quality_gate, "_launch_detached", lambda cmd, cwd, log: launched.append((cmd, cwd, log)))
        return {"main": main, "work": work, "launched": launched}

    @staticmethod
    def _seed(world: dict[str, Any]) -> tuple[list[str], Path, Path]:
        gate = str(Path(quality_gate.__file__).resolve())
        return (
            [sys.executable, gate, "--seed-testmon", "--detached"],
            world["main"],
            world["main"] / ".testmondata.seed.log",
        )

    def test_the_same_tree_and_a_baseline_adopt_it(
        self, world: dict[str, Any], capsys: pytest.CaptureFixture[str]
    ) -> None:
        with patch.object(quality_gate, "_adopt", return_value=None) as adopt:
            assert quality_gate.after_merge(world["work"]) == 0
        adopt.assert_called_once_with(world["work"] / ".testmondata")
        assert world["launched"] == []
        out = capsys.readouterr().out
        assert out == "Testmon baseline of main: copied from the worktree (main's tree is the worktree's).\n"

    def test_another_tree_means_a_seed(self, world: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> None:
        (world["main"] / "b.txt").write_text("b\n")
        subprocess.run(["git", "-C", str(world["main"]), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(world["main"]), "commit", "-qm", "b"], check=True)
        with patch.object(quality_gate, "_adopt", side_effect=AssertionError("no copy")):
            assert quality_gate.after_merge(world["work"]) == 0
        assert world["launched"] == [self._seed(world)]
        out = capsys.readouterr().out.splitlines()
        assert len(out) == 1
        assert "the main checkout's tree is not the worktree's" in out[0]
        assert "a seed rebuilds it in the background" in out[0]

    def test_a_worktree_that_is_no_checkout_means_a_seed(self, world: dict[str, Any], tmp_path: Path) -> None:
        assert quality_gate.after_merge(tmp_path / "gone") == 0
        assert world["launched"] == [self._seed(world)]

    def test_a_worktree_without_baseline_means_a_seed(
        self, world: dict[str, Any], capsys: pytest.CaptureFixture[str]
    ) -> None:
        (world["work"] / ".testmondata").unlink()
        assert quality_gate.after_merge(world["work"]) == 0
        assert world["launched"] == [self._seed(world)]
        assert "the worktree has no testmon baseline" in capsys.readouterr().out

    def test_a_refused_copy_falls_back_to_a_seed(
        self, world: dict[str, Any], capsys: pytest.CaptureFixture[str]
    ) -> None:
        with patch.object(quality_gate, "_adopt", return_value="a seed is running here"):
            assert quality_gate.after_merge(world["work"]) == 0
        assert world["launched"] == [self._seed(world)]
        out = capsys.readouterr().out
        # The finish's text before QS-580: the last line of `--adopt-testmon`, its tag included (review F-001).
        assert (
            "the worktree's baseline was not copied ([adopt-testmon] .testmondata left as it was: a seed is running here)"
            in out
        )

    def test_a_seed_that_cannot_start_is_a_warning_and_exit_1(
        self, world: dict[str, Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        (world["work"] / ".testmondata").unlink()

        def no_start(*_a: object) -> None:
            raise OSError("no such interpreter")

        monkeypatch.setattr(quality_gate, "_launch_detached", no_start)
        assert quality_gate.after_merge(world["work"]) == 1
        out = capsys.readouterr().out.splitlines()
        assert out == [
            "Warning: the testmon baseline of main was not refreshed: the worktree has no testmon baseline, "
            "and the seed did not start (no such interpreter)."
        ]

    def test_launch_detached_starts_a_process_that_writes_its_log(self, tmp_path: Path) -> None:
        log = tmp_path / "seed.log"
        quality_gate._launch_detached(
            [sys.executable, "-c", "import os; print('sid', os.getsid(0) == os.getpid())"], tmp_path, log
        )
        deadline = time.monotonic() + 20
        while "sid" not in log.read_text() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert log.read_text().strip() == "sid True"

    def test_the_cli_runs_it(self) -> None:
        with (
            patch("sys.argv", ["quality_gate.py", "--after-merge", "/wt"]),
            patch.object(quality_gate, "after_merge", return_value=1) as step,
            pytest.raises(SystemExit) as exc,
        ):
            quality_gate.main()
        assert exc.value.code == 1
        step.assert_called_once_with(Path("/wt"))


def test_adopt_testmon_keeps_its_lines(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """`--adopt-testmon` prints what it did, as before `_adopt` was split out (QS-580)."""
    with patch.object(quality_gate, "_adopt", return_value=None):
        assert quality_gate.adopt_testmon(tmp_path / "db") == 0
    with patch.object(quality_gate, "_adopt", return_value="the seed lock is held"):
        assert quality_gate.adopt_testmon(tmp_path / "db") == 1
    err = capsys.readouterr().err
    assert f"[adopt-testmon] .testmondata replaced by a copy of {tmp_path / 'db'}" in err
    assert "[adopt-testmon] .testmondata left as it was: the seed lock is held" in err


# ---------------------------------------------------------------------------
# QS-580 — CI's project checks are jobs of this gate
# ---------------------------------------------------------------------------

_WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"
_GATE_CMD = "python scripts/quality_gate.py"
_GATE_CALL_RE = re.compile(r"python scripts/quality_gate\.py(?: --ci ([a-z-]+))?")
# The brick, which maps its verbs to the gate's modes.
_BRICK_CMD = "bash scripts/project/verify.sh"


def _workflow(name: str) -> dict:
    import yaml

    return yaml.safe_load((_WORKFLOWS / name).read_text(encoding="utf-8"))


def _workflow_runs(job: dict) -> list[str]:
    return [step["run"] for step in job["steps"] if "run" in step]


def _gate_jobs(job: dict) -> list[str]:
    """The `--ci <job>` names a workflow job passes to the gate."""
    return [m.group(1) for run in _workflow_runs(job) for m in _GATE_CALL_RE.finditer(run) if m.group(1)]


@pytest.mark.parametrize(
    ("workflow_job", "gate_jobs"),
    [
        ("lint", ["lint"]),
        ("typecheck", ["typecheck"]),
        ("test-shard", ["shard"]),
        ("test", ["aggregate"]),
        ("hacs-validate", []),
    ],
)
def test_each_pr_check_is_a_job_of_the_gate(workflow_job: str, gate_jobs: list[str]) -> None:
    assert _gate_jobs(_workflow("pr-quality.yml")["jobs"][workflow_job]) == gate_jobs
    assert set(gate_jobs) <= set(quality_gate.CI_JOBS)


def test_every_gate_job_is_run_by_the_pr_workflow() -> None:
    doc = _workflow("pr-quality.yml")
    called = {name for job in doc["jobs"].values() for name in _gate_jobs(job)}
    assert called == set(quality_gate.CI_JOBS)


def test_the_pr_workflow_holds_the_projects_jobs_only() -> None:
    """QS-582 D2, AC-3, AC-5: the five jobs keep their names; the harness's checks are `sph-harness.yml`'s."""
    jobs = _workflow("pr-quality.yml")["jobs"]
    assert {name: job["name"] for name, job in jobs.items()} == {
        "lint": "Ruff Lint & Format",
        "typecheck": "MyPy Type Check",
        "test-shard": "Tests shard ${{ matrix.shard }}/4",
        "test": "Tests (100% Coverage)",
        "hacs-validate": "HACS Validation",
    }


def test_the_pr_workflow_runs_no_harness_script() -> None:
    """QS-582: the lane check, doc drift and the harness tests run in the harness's workflow."""
    named = [
        f"{name}: {run.strip()}"
        for name, job in _workflow("pr-quality.yml")["jobs"].items()
        for run in _workflow_runs(job)
        if "SPHarness/" in run
    ]
    assert not named, "\n".join(named)


def test_shard_artifacts_reach_the_aggregate_job() -> None:
    """What a shard writes at the repo root is uploaded; the aggregate job reads where it is downloaded."""
    jobs = _workflow("pr-quality.yml")["jobs"]
    upload = next(s for s in jobs["test-shard"]["steps"] if "upload-artifact" in s.get("uses", ""))
    for pattern in (".coverage.shard-", "junit-shard-", "total-collected.txt"):
        assert pattern in upload["with"]["path"]
    assert upload["with"]["include-hidden-files"] is True
    download = next(s for s in jobs["test"]["steps"] if "download-artifact" in s.get("uses", ""))
    aggregate = next(run for run in _workflow_runs(jobs["test"]) if "--ci aggregate" in run)
    assert f"--artifacts {download['with']['path']}" in aggregate


def test_required_check_cannot_be_skipped() -> None:
    """`Tests (100% Coverage)` is the required status check on `main`.

    Renaming it blocks every PR. A skipped required check counts as passing,
    so the job must run when a shard fails (`!cancelled()`, not `always()`,
    which would turn a cancelled run red) and then fail on the shards' result.
    QS-582 D3: it needs the shards only; the harness's checks block through the finish.
    """
    job = _workflow("pr-quality.yml")["jobs"]["test"]
    assert job["name"] == "Tests (100% Coverage)"
    condition = str(job["if"])
    assert "!cancelled()" in condition
    assert "always()" not in condition
    assert job["needs"] == ["test-shard"]
    shard_gate = [step for step in job["steps"] if str(step.get("if", "")) == "needs.test-shard.result != 'success'"]
    assert len(shard_gate) == 1
    assert "exit 1" in shard_gate[0]["run"]
    assert "needs.harness" not in str(job)


def test_coverage_pin_matches_requirements() -> None:
    """The shards' data is written and read by the same coverage version."""
    pins = {
        m.group(1)
        for run in _workflow_runs(_workflow("pr-quality.yml")["jobs"]["test"])
        for m in re.finditer(r"coverage==([\d.]+)", run)
    }
    required = re.search(
        r"^coverage==([\d.]+)", (_WORKFLOWS.parent.parent / "requirements_test.txt").read_text(), re.MULTILINE
    )
    assert required
    assert pins == {required.group(1)}


def test_the_jobs_that_install_the_requirements_do_it_alike() -> None:
    """QS-640 AC-2: the three jobs install with the same `uv`, and set up no pip cache.

    The pin is a copy of the version that Home Assistant requires: it moves with it.
    """
    uv = next(r for r in importlib.metadata.requires("homeassistant") or [] if r.startswith("uv=="))
    jobs = _workflow("pr-quality.yml")["jobs"]
    installing = {name for name, job in jobs.items() if any("requirements.txt" in r for r in _workflow_runs(job))}
    assert installing == {"lint", "typecheck", "test-shard"}
    for name in sorted(installing):
        steps = {step.get("name"): step for step in jobs[name]["steps"]}
        assert steps["Install dependencies"]["run"].splitlines() == [
            f"pip install {uv}",
            "uv pip install --system -r requirements.txt -r requirements_test.txt",
        ], name
        assert steps["Set up Python 3.14"]["with"] == {"python-version": "3.14"}, name


@pytest.mark.parametrize("job_name", ["test-shard", "test"])
def test_jobs_that_install_packages_drop_their_credentials(job_name: str) -> None:
    job = _workflow("pr-quality.yml")["jobs"][job_name]
    assert job["permissions"] == {"contents": "read"}
    checkouts = [step for step in job["steps"] if "actions/checkout" in str(step.get("uses", ""))]
    assert checkouts
    for step in checkouts:
        assert step["with"]["persist-credentials"] is False


def test_no_pr_quality_job_holds_an_issues_token() -> None:
    for name, job in _workflow("pr-quality.yml")["jobs"].items():
        assert "issues" not in job.get("permissions", {}), f"job {name} must not hold an issues-scoped token"


def test_the_pr_checks_run_on_prs_to_every_branch() -> None:
    """QS-540 AC-9: no ``branches`` filter, the event types kept."""
    trigger = _workflow("pr-quality.yml")[True]["pull_request"]  # YAML 1.1 reads the key `on` as true
    assert trigger == {"types": ["opened", "synchronize", "reopened"]}


@pytest.mark.parametrize("workflow", ["pr-quality.yml", "release.yml"])
def test_workflows_run_no_test_or_lint_command_of_their_own(workflow: str) -> None:
    """The commands live in the gate: a tool called from YAML is a second
    implementation."""
    tools = re.compile(r"(?<![\w./-])(pytest|ruff|mypy|coverage (?:combine|report))\b")
    direct = [
        f"{name}: {run.strip()}"
        for name, job in _workflow(workflow)["jobs"].items()
        for run in _workflow_runs(job)
        if tools.search(run) and _GATE_CMD not in run and _BRICK_CMD not in run
    ]
    assert not direct, "\n".join(direct)


def test_shard_matrix_matches_the_gate() -> None:
    """The matrix, the job's display name and the gate agree on the number of shards."""
    job = _workflow("pr-quality.yml")["jobs"]["test-shard"]
    assert job["strategy"]["matrix"]["shard"] == list(range(1, quality_gate.CI_SPLITS + 1))
    assert job["name"].endswith(f"/{quality_gate.CI_SPLITS}")
    run = next(run for run in _workflow_runs(job) if "--ci shard" in run)
    assert "--shard ${{ matrix.shard }}" in run


# ---------------------------------------------------------------------------
# QS-616 AC-1 — the bricks map their verbs to the gate's modes
# ---------------------------------------------------------------------------


@pytest.fixture
def brick_tree(tmp_path: Path) -> Path:
    """A tree that holds the real bricks and a gate that says how it was started."""
    root = tmp_path / "repo"
    shutil.copytree(SCRIPTS_DIR / "project", root / "scripts" / "project")
    shutil.copy2(SCRIPTS_DIR / "brick-python.sh", root / "scripts")
    recorder = "import os, sys\nprint(os.getcwd(), *sys.argv[1:], sep='|')\nsys.exit(int(os.environ.get('CODE', 0)))\n"
    (root / "scripts" / "quality_gate.py").write_text(recorder, encoding="utf-8")
    (root / "venv" / "bin").mkdir(parents=True)
    (root / "venv" / "bin" / "python").symlink_to(sys.executable)
    return root


def _brick(root: Path, name: str, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    """The brick started from another directory: it goes to its tree's root."""
    return subprocess.run(
        ["bash", str(root / "scripts" / "project" / name), *args],
        cwd="/",
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("name", "args", "gate"),
    [
        ("verify.sh", ["check"], ["--check"]),
        (
            "verify.sh",
            ["test", "tests/a b.py", "tests/b.py::t[x y]"],
            ["--quick", "tests/a b.py", "tests/b.py::t[x y]"],
        ),
        ("verify.sh", ["test-impacted"], ["--impacted"]),
        ("verify.sh", ["test-all"], ["--test-all"]),
        ("after_merge.sh", ["/w t"], ["--after-merge", "/w t"]),
    ],
)
def test_a_brick_starts_the_gate(brick_tree: Path, name: str, args: list[str], gate: list[str]) -> None:
    for code in (0, 1, 2):
        result = _brick(brick_tree, name, *args, CODE=str(code))
        assert (result.returncode, result.stderr) == (code, "")
        assert result.stdout == "|".join([str(brick_tree.resolve()), *gate]) + "\n"


@pytest.mark.parametrize("args", [[], ["lint"]])
def test_an_unknown_verb_could_not_run(brick_tree: Path, args: list[str]) -> None:
    result = _brick(brick_tree, "verify.sh", *args)
    assert (result.returncode, result.stdout) == (2, "")
    assert result.stderr.startswith("Usage: ")


@pytest.mark.parametrize(
    ("name", "args"), [("verify.sh", ["check"]), ("after_merge.sh", ["/wt"]), ("release.sh", ["2026.1.1.0"])]
)
def test_without_a_venv_the_brick_takes_the_python_of_the_path(
    brick_tree: Path, tmp_path: Path, name: str, args: list[str]
) -> None:
    """A CI runner; and no Python at all is "could not run", for every brick (review F-002)."""
    (brick_tree / "venv" / "bin" / "python").unlink()
    (brick_tree / "scripts" / "release-step.py").write_text("", encoding="utf-8")
    tools = tmp_path / "bin"
    tools.mkdir()
    for tool in ("bash", "dirname", "basename"):
        (tools / tool).symlink_to(shutil.which(tool) or tool)
    missing = _brick(brick_tree, name, *args, PATH=str(tools))
    assert (missing.returncode, missing.stdout) == (2, "")
    assert missing.stderr.startswith(f"{name}: no Python")
    (tools / "python").symlink_to(sys.executable)
    assert _brick(brick_tree, name, *args, PATH=str(tools)).returncode == 0


# ---------------------------------------------------------------------------
# QS-579 — the project's own steps: the bricks `worktree.sh` and `release.sh`
# ---------------------------------------------------------------------------

_ROOT = SCRIPTS_DIR.parent
_WORKTREE_BRICK = SCRIPTS_DIR / "project" / "worktree.sh"
_RELEASE_STEP = SCRIPTS_DIR / "release-step.py"
_PACKAGES = Path("custom_components")
_INTEGRATION = _PACKAGES / "quiet_solar"
_MANIFEST = _INTEGRATION / "manifest.json"


@pytest.fixture
def isolated_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """`git <args>` in a directory, with no configuration of the user's or the system's, global excludes included."""
    home = tmp_path / "home"
    home.mkdir()
    for key in ("HOME", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(key, str(home))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
        monkeypatch.delenv(key, raising=False)
    identity = ("-c", "user.name=Author", "-c", "user.email=author@example.invalid")

    def git(directory: Path, *args: str) -> str:
        return subprocess.run(
            ["git", *identity, *args], cwd=directory, check=True, capture_output=True, text=True
        ).stdout

    yield git


@pytest.fixture
def main_checkout(tmp_path: Path, isolated_git: Any) -> Path:
    """A main checkout with a tracked and an untracked item in `config/`, a `venv` and the two caches."""
    main = tmp_path / "main"
    for relative, text in {
        "config/configuration.yaml": "tracked: true\n",
        "config/secrets.yaml": "x: 1\n",
        "config/.storage/auth": "{}",
        "venv/bin/python": "#!/bin/sh\n",
        ".mypy_cache/cache.json": "{}",
        ".testmondata": "testmon",
    }.items():
        (main / relative).parent.mkdir(parents=True, exist_ok=True)
        (main / relative).write_text(text, encoding="utf-8")
    isolated_git(main, "init", "-q")
    isolated_git(main, "add", "config/configuration.yaml")
    isolated_git(main, "commit", "-q", "-m", "main")
    return main


def _worktree_brick(*args: str | Path, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(_WORKTREE_BRICK), *map(str, args)], cwd=cwd, capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize("tracked_package", [False, True], ids=["no-tracked-package", "a-tracked-package"])
def test_the_worktree_brick_links_and_copies(
    main_checkout: Path, isolated_git: Any, tmp_path: Path, tracked_package: bool
) -> None:
    """`venv` and the untracked `config/` items are linked, a tracked one is checked out; each untracked package is
    linked, the directory created when no tracked package puts it there, but the integration and `__pycache__`; the
    two caches are copies, not links. The harness's environment is the harness's script's to link."""
    main = main_checkout
    if tracked_package:
        (main / _INTEGRATION).mkdir(parents=True)
        (main / _INTEGRATION / "__init__.py").write_text('"""The integration."""\n', encoding="utf-8")
        isolated_git(main, "add", str(_INTEGRATION))
        isolated_git(main, "commit", "-q", "-m", "the integration")
    wt = tmp_path / "worktrees" / "wt"
    isolated_git(main, "worktree", "add", "-q", "-b", "wt", str(wt))
    (main / _PACKAGES / "other").mkdir(parents=True)
    (main / _PACKAGES / "other" / "__init__.py").touch()
    (main / _PACKAGES / "__pycache__").mkdir()
    (main / ".sph" / "venv").mkdir(parents=True)

    result = _worktree_brick(main, wt, cwd=wt)
    assert result.returncode == 0, result.stdout + result.stderr
    for item in ("venv", "config/secrets.yaml", "config/.storage", _PACKAGES / "other"):
        assert (wt / item).is_symlink(), item
        assert (wt / item).readlink() == main / item
    assert (wt / "config" / "configuration.yaml").is_file()
    assert not (wt / "config" / "configuration.yaml").is_symlink()
    assert not (wt / _PACKAGES / "__pycache__").exists()
    if tracked_package:
        assert (wt / _INTEGRATION / "__init__.py").is_file()
        assert not (wt / _INTEGRATION).is_symlink()
    else:
        assert not (wt / _INTEGRATION).exists()
    for cache in (".mypy_cache", ".testmondata"):
        assert (wt / cache).exists()
        assert not (wt / cache).is_symlink()
    assert (wt / ".testmondata").read_text(encoding="utf-8") == "testmon"
    assert not (wt / ".sph").exists()


def test_the_worktree_brick_prints_the_activation_hint_last(main_checkout: Path, tmp_path: Path) -> None:
    """A missing cache warns."""
    shutil.rmtree(main_checkout / ".mypy_cache")
    wt = tmp_path / "wt"
    wt.mkdir()
    result = _worktree_brick(main_checkout, wt, cwd=wt)
    assert result.returncode == 0, result.stdout + result.stderr
    lines = result.stdout.splitlines()
    assert lines[-1] == "To activate the venv: source venv/bin/activate"
    assert "Warning: .mypy_cache absent in main worktree — first inner-loop run will be slower" in lines
    assert "Seeded .testmondata from main worktree" in lines


@pytest.mark.parametrize("args", [[], ["<main>"], ["<main>", "<missing>"]])
def test_the_worktree_brick_needs_two_directories(main_checkout: Path, tmp_path: Path, args: list[str]) -> None:
    given = [{"<main>": main_checkout, "<missing>": tmp_path / "missing"}[arg] for arg in args]
    result = _worktree_brick(*given, cwd=tmp_path)
    assert result.returncode == 2
    assert result.stderr.startswith("Usage: ")


def _release_step(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_RELEASE_STEP), *args], cwd=cwd, capture_output=True, text=True, check=False
    )


def test_the_release_step_bumps_the_version_and_nothing_else(tmp_path: Path) -> None:
    """The manifest's `version` is the version given; every other byte of the file stays."""
    manifest = tmp_path / _MANIFEST
    manifest.parent.mkdir(parents=True)
    before = '{\n  "domain": "x",\n  "requirements": ["a==1"],\n  "version":  "2026.1.1.0",\n  "z": 1\n}\n'
    manifest.write_text(before, encoding="utf-8")
    result = _release_step(tmp_path, "2026.12.15.3")
    assert result.returncode == 0, result.stdout + result.stderr
    after = manifest.read_text(encoding="utf-8")
    assert after == before.replace('"version":  "2026.1.1.0"', '"version": "2026.12.15.3"')
    assert json.loads(after)["version"] == "2026.12.15.3"


def test_the_release_brick_starts_the_step_in_its_checkout(brick_tree: Path) -> None:
    """The brick goes to the root of the checkout it is in, whatever the directory it is started from."""
    shutil.copy(_RELEASE_STEP, brick_tree / "scripts")
    manifest = brick_tree / _MANIFEST
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"version": "1"}\n', encoding="utf-8")
    result = _brick(brick_tree, "release.sh", "2026.12.15.3")
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(manifest.read_text(encoding="utf-8")) == {"version": "2026.12.15.3"}


def test_the_release_step_fails_without_the_manifest(tmp_path: Path) -> None:
    result = _release_step(tmp_path, "2026.12.15.0")
    assert result.returncode == 1
    assert "manifest.json" in result.stderr


@pytest.mark.parametrize("args", [[], [""], ["a", "b"]])
def test_the_release_step_needs_one_version(tmp_path: Path, args: list[str]) -> None:
    result = _release_step(tmp_path, *args)
    assert result.returncode == 2
    assert result.stderr.startswith("Usage: ")


def test_the_release_runs_the_projects_checks_alone() -> None:
    """QS-634 D4: the project's checks and tests by its brick, then nothing: a release needs no other repository."""
    runs = [run.strip() for run in _workflow_runs(_workflow("release.yml")["jobs"]["quality-gate"])]
    assert runs[-2:] == [f"{_BRICK_CMD} check", f"{_BRICK_CMD} test-all"]
    assert "SPHarness" not in (_WORKFLOWS / "release.yml").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# The project's issues and what git ignores
# ---------------------------------------------------------------------------


@pytest.fixture
def triage_script() -> str:
    return _workflow("issue-triage.yml")["jobs"]["triage"]["steps"][0]["with"]["script"]


@pytest.mark.parametrize(
    ("label", "patterns"),
    [
        ("area:solver", [r"/\bsolver\b/", r"/\bconstraints?\b/"]),
        ("area:charger", [r"/\bchargers?\b/", r"/\bocpp\b/", r"/\bwallbox\b/"]),
        ("area:car", [r"/\bcars?\b/", r"/\bvehicles?\b/", r"/\bev\b/"]),
        ("area:battery", [r"/\bbatter(y|ies)\b/", r"/\bstorage\b/"]),
        ("area:person", [r"/\bpersons?\b/", r"/\bpresence\b/"]),
        ("area:ui", [r"/\bdashboards?\b/", r"/\bui\b/"]),
        # Both config phrases take the same separators: `config-entry` and `config_entry` match.
        ("area:config", [r"/\bconfig[ _-]?flow\b/", r"/\bconfig[ _-]?entr(y|ies)\b/"]),
        (
            "area:dev-pipeline",
            [r"/\b(harness|pipeline|agents?|workflow|worktree|quality gate|lanes?|launcher|testmon)\b/"],
        ),
    ],
)
def test_triage_labels_an_issue_by_its_keywords(triage_script: str, label: str, patterns: list[str]) -> None:
    assert f"'{label}'" in triage_script
    for pattern in patterns:
        assert pattern in triage_script, f"{label} must match via {pattern}"


def test_triage_has_no_naive_substring_matching(triage_script: str) -> None:
    """The #293 bug class: `includes('ev')` fired on "dev", `includes('ui')` on "quiet", `includes('config')` on every
    factory issue. Substring matching is banned wholesale."""
    assert ".includes(" not in triage_script


@pytest.mark.parametrize(
    ("form", "labels"),
    [
        ("bug-product", ["kind:bug", "target:product"]),
        ("feature-product", ["kind:feature", "target:product"]),
        ("bug-factory", ["kind:bug", "target:factory", "area:dev-pipeline"]),
        ("feature-factory", ["kind:feature", "target:factory", "area:dev-pipeline"]),
    ],
)
def test_an_issue_form_carries_exactly_its_labels(form: str, labels: list[str]) -> None:
    import yaml

    path = _ROOT / ".github" / "ISSUE_TEMPLATE" / f"{form}.yml"
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["labels"] == labels


def test_gitignore_ends_with_one_line_break() -> None:
    text = (_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert not text.endswith("\n\n"), ".gitignore ends with a blank line"


def test_staging_the_packages_takes_no_third_party_integration(isolated_git: Any, tmp_path: Path) -> None:
    """QS-581 F-001: `git add custom_components/` (the product implement agent's staging) stages the integration and
    the `__init__.py` beside it, never another integration, a new one included, symlinked in as the worktree brick
    does: none needs its own line."""
    repo = tmp_path / "repo"
    elsewhere = tmp_path / "elsewhere" / "brand_new_integration"
    plain = repo / _PACKAGES / "plain_integration"
    for directory in (elsewhere, plain, repo / _INTEGRATION):
        directory.mkdir(parents=True)
        (directory / "manifest.json").write_text("{}\n", encoding="utf-8")
    shutil.copy(_ROOT / ".gitignore", repo)
    (repo / _PACKAGES / "__init__.py").touch()
    (repo / _PACKAGES / "brand_new_integration").symlink_to(elsewhere, target_is_directory=True)
    isolated_git(repo, "init", "-q")
    isolated_git(repo, "add", f"{_PACKAGES}/")
    staged = isolated_git(repo, "diff", "--cached", "--name-only").split()
    assert sorted(staged) == [f"{_PACKAGES}/__init__.py", str(_MANIFEST)]


@pytest.mark.parametrize("name", [".claude/settings.json", "AGENTS.md", "CLAUDE.md"])
def test_the_agents_are_sent_to_the_harness_not_to_the_gate(name: str) -> None:
    """QS-580 AC-5: these files name `verify.py` and its modes; naming this module, a test file, calls no gate."""
    assert re.search(r"(?<!test_)quality_gate", (_ROOT / name).read_text(encoding="utf-8")) is None


# ---------------------------------------------------------------------------
# QS-616 AC-7 — no file of the project imports or starts a file of the harness
# ---------------------------------------------------------------------------

# The harness's own files, which a project's file may name in a comment or a message only.
_HARNESS_FILE_RE = re.compile(r"SPHarness/[\w./-]+\.(?:py|sh)\b")


def _project_files(*patterns: str) -> list[str]:
    """The project's files: tracked, or new and not ignored."""
    listing = ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *patterns]
    out = subprocess.run(listing, cwd=_ROOT, capture_output=True, text=True, check=True).stdout
    harness = (".claude/", ".github/workflows/sph-harness.yml")
    # A file deleted and not yet committed is listed too.
    return [f for f in out.split("\0") if f and not f.startswith(harness) and (_ROOT / f).is_file()]


def _python_ties(source: str, modules: set[str], names_files: bool) -> list[str]:
    """What ties a Python source to the harness: an import of one of its `modules`, or, with `names_files`, a string
    that names one of its files or its scripts' directory."""
    import ast

    tree = ast.parse(source)
    prose = {
        id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }
    ties: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            ties += [alias.name for alias in node.names if alias.name.split(".")[0] in modules]
        elif isinstance(node, ast.ImportFrom) and not node.level and (node.module or "").split(".")[0] in modules:
            ties.append(node.module or "")
        elif names_files and isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in prose:
            if _HARNESS_FILE_RE.search(node.value) or node.value.rstrip("/") in ("SPHarness", "SPHarness/scripts"):
                ties.append(node.value)
    return ties


def _shell_ties(source: str) -> list[str]:
    """The lines of a shell script or a workflow that name a harness's file, comments and `echo` apart."""
    lines = [line.strip() for line in source.splitlines()]
    return [line for line in lines if not line.startswith(("#", "echo ")) and _HARNESS_FILE_RE.search(line)]


def test_no_project_file_imports_or_starts_the_harness() -> None:
    # With the submodule not filled, as in CI's shards, only the package's name is known: an import of a module of the
    # harness fails there by itself.
    modules = {"SPHarness", *(path.stem for path in (_ROOT / "SPHarness" / "scripts").glob("*.py"))} - {"__init__"}
    python = _project_files("*.py", "*.pyi")
    shell = _project_files("*.sh", ".github/workflows/*.yml")
    assert {"scripts/quality_gate.py", "tests/test_quality_gate.py"} <= set(python)
    assert {"setenv.sh", "scripts/project/verify.sh", ".github/workflows/release.yml"} <= set(shell)
    found = [
        f"{name}: {tie}"
        for name in python
        # This module's change sets and this guard name the harness's files as data.
        for tie in _python_ties(
            (_ROOT / name).read_text(encoding="utf-8"), modules, name != "tests/test_quality_gate.py"
        )
    ]
    found += [f"{name}: {tie}" for name in shell for tie in _shell_ties((_ROOT / name).read_text(encoding="utf-8"))]
    assert not found, "\n".join(found)


def test_the_guard_sees_an_import_and_a_start() -> None:
    modules = {"SPHarness", "change_set"}
    source = (
        '"""Read SPHarness/scripts/verify.py."""\n'
        "import change_set\nfrom SPHarness.scripts import utils\nfrom .change_set import x\n"
        'RUN = ["python", "SPHarness/scripts/verify.py"]\nsys.path.insert(0, ROOT / "SPHarness" / "scripts")\n'
        'IGNORE = "--ignore=SPHarness/tests"\n'
    )
    ties = ["change_set", "SPHarness.scripts", "SPHarness/scripts/verify.py", "SPHarness"]
    assert sorted(_python_ties(source, modules, True)) == sorted(ties)
    assert _python_ties(source, modules, False) == ["change_set", "SPHarness.scripts"]
    shell = "# SPHarness/scripts/a.sh\necho run SPHarness/scripts/b.py\n  bash SPHarness/scripts/c.sh\nls SPHarness/\n"
    assert _shell_ties(shell) == ["bash SPHarness/scripts/c.sh"]


# ---------------------------------------------------------------------------
# QS-292 — the shards' reconciliation (`scripts/ci_reconcile_shards.py`)
# ---------------------------------------------------------------------------


def _write_junit(path: Path, cases: list[tuple[str, str]]) -> None:
    """Write a minimal pytest-shaped JUnit XML file for ``cases``.

    ``cases`` is a list of ``(classname, name)`` pairs, so a test can
    control cross-shard uniqueness explicitly.
    """
    body = "".join(f'<testcase classname="{classname}" name="{name}" time="0.01"/>' for classname, name in cases)
    path.write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        f'<testsuites><testsuite name="pytest" tests="{len(cases)}">'
        f"{body}</testsuite></testsuites>",
        encoding="utf-8",
    )


def _make_shard_dir(
    tmp_path: Path,
    shard_sizes: list[int],
    collected: int | str | None,
    indices: list[int] | None = None,
) -> Path:
    """Populate ``tmp_path`` with JUnit shard files and a collected count.

    Each shard gets its own ``classname``, so the synthetic
    ``(classname, name)`` pairs are unique across shards unless a test
    deliberately arranges a collision.
    """
    shard_indices = indices if indices is not None else list(range(1, len(shard_sizes) + 1))
    for idx, size in zip(shard_indices, shard_sizes, strict=True):
        cases = [(f"tests.test_shard{idx}", f"test_{i}") for i in range(size)]
        _write_junit(tmp_path / f"junit-shard-{idx}.xml", cases)
    if collected is not None:
        (tmp_path / "total-collected.txt").write_text(f"{collected}\n", encoding="utf-8")
    return tmp_path


def test_happy_path_prints_counts_and_exits_zero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Four shards whose executed sum equals the collected total → exit 0."""
    _make_shard_dir(tmp_path, [3, 2, 4, 1], collected=10)
    rc = ci_reconcile_shards.main([str(tmp_path), "--splits", "4"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "executed=10 collected=10" in out
    assert "::error::" not in out


def test_wrong_junit_file_count_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Three JUnit files against ``--splits 4`` → one ::error:: line, exit 1."""
    _make_shard_dir(tmp_path, [3, 3, 4], collected=10)
    rc = ci_reconcile_shards.main([str(tmp_path), "--splits", "4"])
    out = capsys.readouterr().out
    assert rc == 1
    assert out.count("::error::") == 1
    assert "expected 4 JUnit shard files" in out
    assert "found 3" in out


def test_missing_artifacts_error_names_the_remedy(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Zero artifacts (expired) → the error tells the user to re-run ALL jobs.

    Review fix #01 S5: a delayed "Re-run failed jobs" on the aggregation
    job alone downloads nothing once the shard artifacts have expired.
    It fails safe, but the message must say how to clear it.
    """
    (tmp_path / "total-collected.txt").write_text("10\n", encoding="utf-8")
    rc = ci_reconcile_shards.main([str(tmp_path), "--splits", "4"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "found 0" in out
    assert "expired" in out
    assert "re-run ALL jobs" in out


def test_unexpected_artifact_name_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A non-numeric shard suffix → one ::error:: line naming it, exit 1."""
    _make_shard_dir(tmp_path, [3, 2, 4], collected=10)
    _write_junit(tmp_path / "junit-shard-oops.xml", [("tests.x", "test_a")])
    rc = ci_reconcile_shards.main([str(tmp_path), "--splits", "4"])
    out = capsys.readouterr().out
    assert rc == 1
    assert out.count("::error::") == 1
    assert "junit-shard-oops.xml" in out


def test_shard_indices_must_be_one_through_n(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Right file COUNT but wrong index set → exit 1.

    Review fix #01 S2(a): a missing shard 3 plus a stray shard 99 passes
    a count-only check. (Two files with the SAME index cannot coexist in
    one directory, so the index-set equality is what covers that class.)
    """
    _make_shard_dir(tmp_path, [3, 2, 4, 1], collected=10, indices=[1, 2, 4, 99])
    rc = ci_reconcile_shards.main([str(tmp_path), "--splits", "4"])
    out = capsys.readouterr().out
    assert rc == 1
    assert out.count("::error::") == 1
    assert "shard indices" in out
    assert "99" in out


def test_missing_total_collected_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """No ``total-collected.txt`` → one ::error:: line, exit 1."""
    _make_shard_dir(tmp_path, [3, 2, 4, 1], collected=None)
    rc = ci_reconcile_shards.main([str(tmp_path), "--splits", "4"])
    out = capsys.readouterr().out
    assert rc == 1
    assert out.count("::error::") == 1
    assert "total-collected.txt" in out


def test_unparseable_collected_count_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Garbage in ``total-collected.txt`` → one ::error:: line, exit 1."""
    _make_shard_dir(tmp_path, [3, 2, 4, 1], collected="not-a-number")
    rc = ci_reconcile_shards.main([str(tmp_path), "--splits", "4"])
    out = capsys.readouterr().out
    assert rc == 1
    assert out.count("::error::") == 1
    assert "unreadable collected count" in out


def test_undecodable_collected_count_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Undecodable bytes → the same single ::error:: line, not a traceback.

    Review fix #01 N7: ``read_text`` can raise ``OSError`` /
    ``UnicodeDecodeError`` as well as ``ValueError`` from ``int()``; the
    module docstring promises one ``::error::`` line for every failure.
    """
    _make_shard_dir(tmp_path, [3, 2, 4, 1], collected=None)
    (tmp_path / "total-collected.txt").write_bytes(b"\xff\xfe\x00garbage")
    rc = ci_reconcile_shards.main([str(tmp_path), "--splits", "4"])
    out = capsys.readouterr().out
    assert rc == 1
    assert out.count("::error::") == 1
    assert "unreadable collected count" in out


def test_unparseable_junit_xml_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A truncated JUnit file → one ::error:: line naming it, exit 1."""
    _make_shard_dir(tmp_path, [3, 2, 4], collected=10)
    (tmp_path / "junit-shard-4.xml").write_text("<testsuites><testsuite", encoding="utf-8")
    rc = ci_reconcile_shards.main([str(tmp_path), "--splits", "4"])
    out = capsys.readouterr().out
    assert rc == 1
    assert out.count("::error::") == 1
    assert "unparseable JUnit XML" in out
    assert "junit-shard-4.xml" in out


def test_offsetting_duplicate_and_drop_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A test run twice while another never runs → exit 1.

    Review fix #01 S2(b): the counts still BALANCE here (executed ==
    collected == 10), so a count-only guard exits 0 while the split is
    not a partition. Identity, not arithmetic, is what catches it.
    """
    _make_shard_dir(tmp_path, [3, 2, 4, 1], collected=10)
    # Shard 2 re-runs one of shard 1's cases instead of its own second
    # case: the total is unchanged, but one pair is now duplicated and
    # another was never executed anywhere.
    _write_junit(
        tmp_path / "junit-shard-2.xml",
        [("tests.test_shard1", "test_0"), ("tests.test_shard2", "test_0")],
    )
    rc = ci_reconcile_shards.main([str(tmp_path), "--splits", "4"])
    out = capsys.readouterr().out
    assert rc == 1
    assert out.count("::error::") == 1
    assert "duplicate" in out
    assert "not a partition" in out


def test_count_mismatch_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Executed sum != collected total → one ::error:: line, exit 1."""
    _make_shard_dir(tmp_path, [3, 2, 4, 1], collected=11)
    rc = ci_reconcile_shards.main([str(tmp_path), "--splits", "4"])
    out = capsys.readouterr().out
    assert rc == 1
    assert out.count("::error::") == 1
    assert "executed test count 10" in out
    assert "collected 11" in out

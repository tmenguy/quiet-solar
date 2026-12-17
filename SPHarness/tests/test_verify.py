"""``verify.py``: the harness's one entry point to verify a tree.

The project's part is the brick ``scripts/project/verify.sh`` of the tree
``verify.py`` checks. Here that tree is a directory of the test whose brick is
a recorder: each call records its verb, its arguments, its directory and what
it was handed, and exits with the code the test chose for the verb. The
harness's tests are never started: their pytest is a fake, recorded in the
same list, so that the list is the order of the run.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from SPHarness.tests._paths import HARNESS_SCRIPTS
from SPHarness.tests._sample import SAMPLE_BASE, SAMPLE_NAMES, SAMPLE_SETTINGS, SAMPLE_TESTS, Sample
from SPHarness.tests.conftest import harness_missing, write_brick, write_harness_python, write_settings, write_step

# One JSON line per call; the changed paths are copied, since their file goes with the run.
RECORDER = """\
{
    printf '{"verb": "%s", "cwd": "%s", "base": "%s", "args": "' "$1" "$PWD" "${SPH_BASE-unset}"
    shift
    printf '%s|' "$@"
    printf '", "listed": "%s"}\\n' "${SPH_CHANGED_FILES:+$(tr '\\n' '|' <"$SPH_CHANGED_FILES")}${SPH_CHANGED_FILES-unset}"
} >>calls.jsonl
"""


class Tree:
    """The tree ``verify.py`` checks, its recording brick, and what ran."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def brick(self, **codes: int) -> None:
        """The brick ``verify.sh``; the verb ``<name>`` (``_`` for ``-``) exits with its code, 0 by default."""
        cases = "".join(f"    {name.replace('_', '-')}) exit {code} ;;\n" for name, code in codes.items())
        write_brick(self.root, "verify.sh", f'verb="$1"\n{RECORDER}case "$verb" in\n{cases}    *) exit 0 ;;\nesac')

    def record(self, **call: Any) -> None:
        with open(self.root / "calls.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(call) + "\n")

    def calls(self) -> list[dict[str, Any]]:
        calls = self.root / "calls.jsonl"
        if not calls.exists():
            return []
        return [json.loads(line) for line in calls.read_text(encoding="utf-8").splitlines()]

    def order(self) -> list[str]:
        """The verbs, ``harness`` for each run of the harness's tests, and ``project checks`` for their second run."""
        return [call["verb"] for call in self.calls()]


@pytest.fixture
def vf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """``verify``, checking the tree ``<tmp>/tree``, whose label cache is there, on no task branch, with no base."""
    import change_set  # type: ignore[import-not-found]
    import verify  # type: ignore[import-not-found]

    root = tmp_path.resolve() / "tree"
    root.mkdir()
    monkeypatch.setattr(verify, "REPO_ROOT", root)
    monkeypatch.setattr(change_set, "REPO_ROOT", root)
    monkeypatch.setattr(change_set, "LABEL_CACHE_FILE", root / ".lane_check_cache")
    monkeypatch.setattr(change_set, "task_issue", lambda branch_override=None: None)
    monkeypatch.setattr(change_set, "fetched_changes", lambda: None)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    return verify


@pytest.fixture
def tree(vf: Any) -> Tree:
    write_harness_python(vf.REPO_ROOT)  # the tree's harness interpreter
    write_settings(vf.REPO_ROOT, SAMPLE_SETTINGS)  # doc drift, a script of its own, reads its paths
    tree = Tree(vf.REPO_ROOT)
    tree.brick()
    return tree


class _Pytest:
    """``subprocess.run`` with no real run of the harness's tests: their pytest is recorded and exits with ``code``,
    the one of the project checks alone with ``checks``; the coverage report prints ``total`` and exits with
    ``total_code``; ``ruff`` and ``mypy`` pass but the ones of ``red``, and the ones of ``missing`` are not there; any
    other command runs. ``held`` is what the directory of each run held when it started."""

    def __init__(
        self, tree: Tree, code: int = 0, total: str = "98.6000", total_code: int = 0, *, checks: int = 0
    ) -> None:
        self.tree = tree
        self.code = code
        self.checks = checks
        self.held: list[list[str]] = []
        self.total = total
        self.total_code = total_code
        self.calls: list[tuple[list[str], dict[str, Any]]] = []
        self.red: set[str] = set()
        self.missing: set[str] = set()
        self.real = subprocess.run

    def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[1:3] == ["-m", "coverage"]:
            self.calls.append((cmd, kwargs))
            return subprocess.CompletedProcess(cmd, self.total_code, stdout=self.total, stderr="no data")
        if cmd[1:3] == ["-m", "pytest"]:
            self.calls.append((cmd, kwargs))
            directory = Path(kwargs["cwd"])
            self.held.append(sorted(path.relative_to(directory).as_posix() for path in directory.rglob("*")))
            checks = "project_check" in cmd
            self.tree.record(verb="project checks" if checks else "harness")
            return subprocess.CompletedProcess(cmd, self.checks if checks else self.code)
        if cmd[1] == "-m" and cmd[2] in ("ruff", "mypy"):
            if cmd[2] in self.missing:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=f"No module named {cmd[2]}")
            if cmd[3:] == ["--version"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="1.0", stderr="")
            self.calls.append((cmd, kwargs))
            name = cmd[3] if cmd[2] == "ruff" else "mypy"
            self.tree.record(verb=name)
            return subprocess.CompletedProcess(cmd, 2 if name in self.red else 0)
        return self.real(cmd, **kwargs)

    def cmds(self) -> list[list[str]]:
        return [cmd for cmd, _ in self.calls]


@pytest.fixture
def fake_pytest(vf: Any, tree: Tree, monkeypatch: pytest.MonkeyPatch) -> _Pytest:
    """The harness's tests pass, with a figure in the band of the floor."""
    _floor(tree)
    run = _Pytest(tree)
    monkeypatch.setattr(vf.subprocess, "run", run)
    return run


def _changes(vf: Any, monkeypatch: pytest.MonkeyPatch, *paths: str, base: str = "abc123") -> None:
    """The change set of the pre-commit run."""
    changes = vf.change_set.Changes(base, sorted(paths))
    monkeypatch.setattr(vf.change_set, "fetched_changes", lambda: changes)


def _last(capfd: pytest.CaptureFixture[str], count: int = 1) -> list[str]:
    """The last ``count`` lines of stderr."""
    return capfd.readouterr().err.splitlines()[-count:]


RERUN = "[verify] rerun the failing tests: python SPHarness/scripts/verify.py --quick <paths>"
# A change set that selects all of the harness's tests: they read a factory file that is not Python as text.
ALL_HARNESS = "SPHarness/docs/x.md"

# --------------------------------------------------------------------------- #
# --quick
# --------------------------------------------------------------------------- #


def test_quick_runs_each_side_then_gives_the_verdict(
    vf: Any, tree: Tree, fake_pytest: _Pytest, capfd: pytest.CaptureFixture[str]
) -> None:
    assert vf.main(["--quick", "SPHarness/tests/test_h.py", "tests/a b.py", "tests/b.py::t"]) == 0
    assert tree.order() == ["test", "harness"]
    call = tree.calls()[0]
    assert (call["args"], call["cwd"]) == ("tests/a b.py|tests/b.py::t|", str(tree.root))
    assert (call["base"], call["listed"]) == ("unset", "unset")
    tests = ["SPHarness/tests/test_h.py", *SETTINGS, "--confcutdir=SPHarness/tests", "-n", "auto"]
    assert fake_pytest.cmds() == [[_python(tree), "-m", "pytest", *tests]]  # not measured
    assert _last(capfd) == ["[verify] PASS"]


@pytest.mark.parametrize(("path", "order"), [("tests/a.py", ["test"]), ("SPHarness/tests", ["harness"])])
def test_quick_starts_nothing_for_a_side_with_no_path(
    vf: Any, tree: Tree, fake_pytest: _Pytest, path: str, order: list[str]
) -> None:
    assert vf.main(["--quick", path]) == 0
    assert tree.order() == order


@pytest.mark.parametrize(
    ("project", "harness", "code", "what", "rerun"),
    [
        (1, 0, 1, "test", True),
        (3, 0, 1, "test", True),
        (2, 0, 2, "test could not run", False),
        (0, 2, 1, "harness tests", False),
        (2, 1, 1, "test could not run, harness tests", False),
        (1, 5, 1, "test, harness tests", True),
    ],
)
def test_quick_says_what_failed(
    vf: Any,
    tree: Tree,
    fake_pytest: _Pytest,
    capfd: pytest.CaptureFixture[str],
    project: int,
    harness: int,
    code: int,
    what: str,
    rerun: bool,
) -> None:
    """0, 1 and 2 are the brick's; any other code of it, and any red run of the harness's tests, is a failure. One
    side never stops the other."""
    tree.brick(test=project)
    fake_pytest.code = harness
    assert vf.main(["--quick", "tests/a.py", "SPHarness/tests/test_h.py"]) == code
    assert tree.order() == ["test", "harness"]
    assert _last(capfd, 2) == [*([RERUN] if rerun else []), f"[verify] FAIL ({what})"]


def test_quick_without_the_harness_environment_could_not_run(
    vf: Any, tree: Tree, fake_pytest: _Pytest, capfd: pytest.CaptureFixture[str]
) -> None:
    Path(_python(tree)).unlink()
    assert vf.main(["--quick", "tests/a.py", "SPHarness/tests/test_h.py"]) == 2
    assert tree.order() == ["test"]
    assert _last(capfd, 2) == [harness_missing(tree.root), "[verify] FAIL (harness tests could not run)"]


# --------------------------------------------------------------------------- #
# --full
# --------------------------------------------------------------------------- #


def test_full_runs_everything_in_order(
    vf: Any, tree: Tree, fake_pytest: _Pytest, capfd: pytest.CaptureFixture[str]
) -> None:
    assert vf.main(["--full"]) == 0
    assert tree.order() == ["check", "test-all", "harness", "project checks"]
    assert "--cov=SPHarness/scripts" in fake_pytest.cmds()[0]
    assert _last(capfd) == ["[verify] PASS"]


@pytest.mark.parametrize(("code", "checks"), [(1, 0), (0, 1), (2, 5)])
def test_full_fails_when_one_of_the_two_harness_runs_does(
    vf: Any, tree: Tree, fake_pytest: _Pytest, capfd: pytest.CaptureFixture[str], code: int, checks: int
) -> None:
    fake_pytest.code, fake_pytest.checks = code, checks
    assert vf.main(["--full"]) == 1
    assert tree.order() == ["check", "test-all", "harness", "project checks"]
    assert _last(capfd) == ["[verify] FAIL (harness tests)"]


def test_full_hands_no_change_set(vf: Any, tree: Tree, fake_pytest: _Pytest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing to choose the checks by, even when the caller has the variables."""
    monkeypatch.setenv("SPH_BASE", "theirs")
    monkeypatch.setenv("SPH_CHANGED_FILES", "/theirs")
    monkeypatch.setattr(vf.change_set, "fetched_changes", lambda: pytest.fail("no change set in the full run"))
    assert vf.main(["--full"]) == 0
    assert {(call["base"], call["listed"]) for call in tree.calls() if "base" in call} == {("unset", "unset")}


def test_a_failed_test_run_does_not_stop_the_harness_tests(
    vf: Any, tree: Tree, fake_pytest: _Pytest, capfd: pytest.CaptureFixture[str]
) -> None:
    tree.brick(test_all=1)
    _floor(tree, "[run]\n")
    assert vf.main(["--full"]) == 1
    assert tree.order() == ["check", "test-all"]  # the floor is read before the harness's run
    assert _last(capfd, 2) == [RERUN, "[verify] FAIL (test-all, harness tests could not run)"]


@pytest.mark.parametrize("mode", ["--commit", "--full"])
@pytest.mark.parametrize(("brick", "code", "what"), [(1, 1, "check"), (4, 1, "check"), (2, 2, "check could not run")])
def test_a_failed_check_stops_before_any_test(
    vf: Any,
    tree: Tree,
    fake_pytest: _Pytest,
    capfd: pytest.CaptureFixture[str],
    mode: str,
    brick: int,
    code: int,
    what: str,
) -> None:
    tree.brick(check=brick)
    assert vf.main([mode]) == code
    assert tree.order() == ["check"]
    assert _last(capfd) == [f"[verify] FAIL ({what}; no test was run)"]


# --------------------------------------------------------------------------- #
# No verify.sh, --after-merge, the usage
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("argv", "last"),
    [
        (["--quick", "tests/a.py"], "[verify] FAIL (test could not run)"),
        (["--commit"], "[verify] FAIL (check could not run; no test was run)"),
        (["--full"], "[verify] FAIL (check could not run; no test was run)"),
    ],
    ids=["quick", "commit", "full"],
)
def test_without_the_brick_the_error_names_it(
    vf: Any, tree: Tree, fake_pytest: _Pytest, capfd: pytest.CaptureFixture[str], argv: list[str], last: str
) -> None:
    brick = tree.root / "scripts" / "project" / "verify.sh"
    brick.unlink()
    assert vf.main(argv) == 2
    error, verdict = _last(capfd, 2)
    assert error.startswith(f"error: {brick} does not exist")
    assert verdict == last


def test_a_shell_that_cannot_start_could_not_run(
    vf: Any, tree: Tree, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    write_brick(tree.root, "after_merge.sh", "exit 0")
    monkeypatch.setenv("PATH", str(tree.root))
    assert vf.main(["--quick", "tests/a.py"]) == 2
    assert "verify.sh could not be started" in capfd.readouterr().err
    assert vf.main(["--after-merge", "/wt"]) == 2
    assert "after_merge.sh could not be started" in capfd.readouterr().err


@pytest.mark.parametrize("code", [0, 1, 7])
def test_after_merge_runs_the_brick_with_the_worktree(
    vf: Any, tree: Tree, tmp_path: Path, capfd: pytest.CaptureFixture[str], code: int
) -> None:
    write_brick(tree.root, "after_merge.sh", f'echo "$PWD $# $1"; exit {code}')
    assert vf.main(["--after-merge", str(tmp_path / "w t")]) == code
    assert capfd.readouterr() == (f"{tree.root} 1 {tmp_path / 'w t'}\n", "")


def test_an_absent_after_merge_prints_nothing(vf: Any, tree: Tree, capfd: pytest.CaptureFixture[str]) -> None:
    assert vf.main(["--after-merge", "/somewhere"]) == 0
    assert capfd.readouterr() == ("", "")


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--full", "--commit"],
        ["--quick"],
        ["--full", "--branch", "x"],
        ["--commit", "--branch", "x"],
        ["--after-merge"],
        ["--nope"],
        ["--harness-tests", "SPHarness/tests/test_a.py"],
        ["--harness-tests", "--changed"],
        ["--harness-tests", "--branch", "x"],
        ["--harness-tests", "--full"],
        ["--harness-checks", "--harness-tests"],
        ["--harness-checks", "SPHarness"],
        ["--harness-checks", "--branch", "x"],
    ],
    ids=lambda argv: " ".join(argv) or "no-mode",
)
def test_usage_errors_exit_2(
    vf: Any, tree: Tree, fake_pytest: _Pytest, argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        vf.main(argv)
    assert exc.value.code == 2
    assert tree.calls() == []
    capsys.readouterr()


@pytest.mark.parametrize("path", ["", "/etc/passwd", "../outside"])
def test_quick_refuses_a_path_outside_the_tree(vf: Any, tree: Tree, path: str) -> None:
    with pytest.raises(SystemExit) as exc:
        vf.main(["--quick", path])
    assert exc.value.code == 2
    assert tree.calls() == []


def test_the_brick_is_the_checked_trees_own(
    vf: Any, sample: Sample, sample_worktree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worktree is checked by its own brick, not by the main checkout's."""
    Tree(sample.main).brick(test=1)
    wt = Tree(sample_worktree)
    wt.brick(test=0)
    monkeypatch.setattr(vf, "REPO_ROOT", sample_worktree)
    assert vf.main(["--quick", "tests/a.py"]) == 0
    assert wt.order() == ["test"]
    assert Tree(sample.main).calls() == []


def test_verify_loads_on_a_bare_interpreter() -> None:
    """CI's lane-check job installs nothing: ``-S`` hides every third-party package."""
    result = subprocess.run(
        [sys.executable, "-S", str(HARNESS_SCRIPTS / "verify.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--commit" in result.stdout


# --------------------------------------------------------------------------- #
# Which side a path of --quick goes to
# --------------------------------------------------------------------------- #


@pytest.fixture
def sides(vf: Any, tree: Tree) -> Any:
    """``_split``, on a tree that holds both sides' tests."""
    for directory in ("tests", "SPHarness/tests", "SPHarness/scripts"):
        (tree.root / directory).mkdir(parents=True, exist_ok=True)
    return vf._split


@pytest.mark.parametrize(
    ("paths", "project", "harness"),
    [
        (["tests/test_a.py"], ["tests/test_a.py"], []),
        (["SPHarness/tests/test_b.py"], [], ["SPHarness/tests/test_b.py"]),
        (["SPHarness/tests/test_b.py::test_c[a/b]"], [], ["SPHarness/tests/test_b.py::test_c[a/b]"]),
        (["tests/test_a.py::test_x[SPHarness/tests]"], ["tests/test_a.py::test_x[SPHarness/tests]"], []),
        (["SPHarness/tests"], [], ["SPHarness/tests"]),
        (["SPHarness/tests/"], [], ["SPHarness/tests/"]),
        (["tests"], ["tests"], []),
        (["."], ["."], ["SPHarness/tests"]),
        (["SPHarness"], [], ["SPHarness/tests"]),
        (["SPHarness/scripts"], ["SPHarness/scripts"], []),
        (["SPHarness/testsuite.py"], ["SPHarness/testsuite.py"], []),
        (["tests/../SPHarness/tests/test_b.py"], [], ["tests/../SPHarness/tests/test_b.py"]),
        ([".", "SPHarness", "tests", "tests"], [".", "tests"], ["SPHarness/tests"]),
        (
            ["SPHarness/tests/test_b.py", "tests/test_a.py", "SPHarness/tests/test_a.py"],
            ["tests/test_a.py"],
            ["SPHarness/tests/test_b.py", "SPHarness/tests/test_a.py"],
        ),
    ],
)
def test_the_split(sides: Any, paths: list[str], project: list[str], harness: list[str]) -> None:
    assert sides(paths) == (project, harness)


def test_absolute_paths_split_alike(sides: Any, tree: Tree) -> None:
    root, tests = str(tree.root), str(tree.root / "SPHarness" / "tests")
    assert sides([root]) == ([root], [tests])
    assert sides([f"{tests}/test_b.py::t"]) == ([], [f"{tests}/test_b.py::t"])


@pytest.mark.parametrize(
    ("target", "given", "project", "harness"),
    [
        ("SPHarness/tests", "link/test_b.py::t", [], ["SPHarness/tests/test_b.py::t"]),
        ("SPHarness/tests", "link", [], ["SPHarness/tests"]),
        ("SPHarness", "link", [], ["SPHarness/tests"]),
        ("SPHarness", "link/tests/test_b.py", [], ["SPHarness/tests/test_b.py"]),
        (".", "link", ["."], ["SPHarness/tests"]),
        (".", "link/SPHarness/tests", [], ["SPHarness/tests"]),
        ("tests", "link", ["link"], []),
    ],
)
def test_a_link_goes_where_it_leads(
    sides: Any, tree: Tree, target: str, given: str, project: list[str], harness: list[str]
) -> None:
    """pytest matches ``--ignore`` and its conftest cut-off by spelling, so the canonical path is
    handed over, absolute."""
    (tree.root / "link").symlink_to(tree.root / target)

    def absolute(paths: list[str]) -> list[str]:
        return [path if path == "link" else str(tree.root / path) for path in paths]

    assert sides([given]) == (absolute(project), absolute(harness))


def test_another_letter_case_is_the_same_path(sides: Any, tree: Tree) -> None:
    if not (tree.root / "spharness").exists():
        pytest.skip("a case-sensitive volume")
    tests = str(tree.root / "SPHarness" / "tests")
    assert sides(["spharness/TESTS/test_b.py"]) == ([], [f"{tests}/test_b.py"])
    assert sides(["SPHARNESS"]) == ([], [tests])


# --------------------------------------------------------------------------- #
# --commit: the lane check, doc drift, check, test-impacted, the harness's tests
# --------------------------------------------------------------------------- #

DOC = "docs/product/concepts/foo.md"
SOURCE = f"{SAMPLE_TESTS}/foo.py"


def _docs(tree: Tree) -> None:
    """A code doc covering a product file of the sample, whose paths the tree's settings give."""
    doc = tree.root / DOC
    doc.parent.mkdir(parents=True)
    doc.write_text(f"---\ncovers:\n  - {SOURCE}\nlast_verified: 2026-12-01\n---\n# Foo\n", encoding="utf-8")
    (tree.root / SOURCE).parent.mkdir(parents=True)
    (tree.root / SOURCE).write_text("# source\n", encoding="utf-8")


def test_commit_runs_everything_in_order_on_one_change_set(
    vf: Any, tree: Tree, fake_pytest: _Pytest, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The base is fetched and the change set computed once, before the first check."""
    _docs(tree)
    real_lane = vf.lane_check.run

    def lane(branch_override: Any = None) -> int:
        tree.record(verb="lane")
        return real_lane(branch_override)

    def changes() -> Any:
        tree.record(verb="changes")
        return vf.change_set.Changes("abc123", [ALL_HARNESS, DOC, SOURCE])

    monkeypatch.setattr(vf.lane_check, "run", lane)
    monkeypatch.setattr(vf.change_set, "fetched_changes", changes)
    assert vf.main(["--commit"]) == 0
    assert tree.order() == ["changes", "lane", "check", "test-impacted", "harness"]
    listed = f"{ALL_HARNESS}|{DOC}|{SOURCE}|"
    for call in tree.calls()[2:4]:
        assert (call["cwd"], call["args"], call["base"]) == (str(tree.root), "|", "abc123")
        assert call["listed"].startswith(listed)
        assert not Path(call["listed"].removeprefix(listed)).exists()  # gone with the run
    out, err = capfd.readouterr()
    assert f"[harness] running all of SPHarness/tests ({ALL_HARNESS} changed: the harness tests read it as text)" in out
    assert "[doc-drift] PASS" in err
    assert err.splitlines()[-1] == "[verify] PASS"


def test_a_failed_lane_check_stops_before_the_checks(
    vf: Any, tree: Tree, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vf.lane_check, "check", lambda branch_override=None: vf.lane_check.LaneCheckResult("NO-LANE"))
    assert vf.main(["--commit"]) == 1
    assert tree.calls() == []
    err = capsys.readouterr().err
    assert "NO-LANE" in err and "[doc-drift]" not in err
    assert err.splitlines()[-1] == "[verify] FAIL (lane check; no test was run)"


def test_a_stale_doc_stops_before_the_checks(
    vf: Any, tree: Tree, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _docs(tree)
    _changes(vf, monkeypatch, SOURCE)
    assert vf.main(["--commit"]) == 1
    assert tree.calls() == []
    err = capsys.readouterr().err.splitlines()
    assert f"[doc-drift] stale: {DOC} (sources: {SOURCE}; last_verified=2026-12-01)" in err
    assert f"[doc-drift]     Doc-OK: {DOC} — <why the doc stays true>" in err
    assert err[-2:] == ["[doc-drift] FAIL", "[verify] FAIL (doc drift; no test was run)"]


def test_an_unknown_change_set_runs_everything(
    vf: Any, tree: Tree, fake_pytest: _Pytest, capfd: pytest.CaptureFixture[str]
) -> None:
    """No base: doc drift skips, the bricks are handed nothing, all of the harness's tests run."""
    assert vf.main(["--commit"]) == 0
    assert tree.order() == ["check", "test-impacted", "harness"]
    assert {call.get("listed") for call in tree.calls()} == {"unset", None}
    out, err = capfd.readouterr()
    assert "[doc-drift] SKIP (the change set could not be computed)" in err
    assert "[harness] running all of SPHarness/tests (the change set could not be computed)" in out


def test_a_change_set_the_harness_tests_do_not_read_runs_none(
    vf: Any, tree: Tree, fake_pytest: _Pytest, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _changes(vf, monkeypatch, "README.md", f"{SAMPLE_TESTS}/test_a.py")
    assert vf.main(["--commit"]) == 0
    assert tree.order() == ["check", "test-impacted"]
    assert "[harness] SKIP (the change set touches nothing the harness tests read)" in capfd.readouterr().out


def test_the_selected_harness_modules_run(
    vf: Any, tree: Tree, fake_pytest: _Pytest, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    select = vf.harness_select
    modules = ["SPHarness/tests/test_a.py", "SPHarness/tests/test_b.py"]
    _changes(vf, monkeypatch, "SPHarness/scripts/a.py")
    monkeypatch.setattr(select, "select", lambda paths, root: select.Selection(select.MODULES, modules, str(paths)))
    fake_pytest.code = 1
    tree.brick(test_impacted=1)
    assert vf.main(["--commit"]) == 1
    assert fake_pytest.cmds() == [
        [_python(tree), "-m", "pytest", *modules, *SETTINGS, "--confcutdir=SPHarness/tests", "-n", "auto"]
    ]
    out, err = capfd.readouterr()
    assert f"[harness] running {' '.join(modules)} (['SPHarness/scripts/a.py'])" in out
    assert out.splitlines()[-1] == PYTEST_RERUN
    assert err.splitlines()[-2:] == [RERUN, "[verify] FAIL (test-impacted, harness tests)"]


def test_the_bricks_get_the_merge_base_and_the_real_change_set(
    sample: Sample, sample_worktree: Path, vf: Any, fake_pytest: _Pytest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a real repository: the base moved on; a commit, a deleted and an untracked file."""
    import change_set  # type: ignore[import-not-found]

    monkeypatch.undo()
    fork = sample.git("rev-parse", "HEAD").stdout.strip()
    (sample.main / "theirs.txt").write_text("x\n")
    sample.git("add", "-A")
    sample.git("commit", "-qm", "the base moves on")
    sample.git("push", "-q")
    for module in (vf, change_set):
        monkeypatch.setattr(module, "REPO_ROOT", sample_worktree)
    monkeypatch.setattr(change_set, "gate_base", lambda: SAMPLE_BASE)
    monkeypatch.setattr(change_set, "task_issue", lambda branch_override=None: None)
    tree = Tree(sample_worktree)
    tree.brick(test_impacted=0)
    write_harness_python(sample_worktree)
    monkeypatch.setattr(vf.subprocess, "run", _Pytest(tree))
    for key in list(sample.env):
        if key.startswith("GIT_"):
            monkeypatch.setenv(key, sample.env[key])
    (sample_worktree / ".gitignore").write_text("calls.jsonl\n.sph/venv\n")
    sample.git("add", ".gitignore", "scripts", cwd=sample_worktree)
    sample.git("commit", "-qm", "one", cwd=sample_worktree)
    (sample_worktree / "README.md").unlink()
    (sample_worktree / "new é.txt").write_text("n\n", encoding="utf-8")
    assert vf.main(["--commit"]) == 0
    for call in tree.calls():
        if call["verb"] != "harness":
            assert call["base"] == fork
            assert call["listed"].startswith(".gitignore|README.md|new é.txt|scripts/project/verify.sh|/")
    # A path that holds a newline: neither variable.
    (tree.root / "calls.jsonl").unlink()
    (sample_worktree / "two\nlines.txt").write_text("n\n")
    assert vf.main(["--commit"]) == 0
    assert {(call.get("base"), call.get("listed")) for call in tree.calls()} <= {("unset", "unset"), (None, None)}


def test_the_checker_runs_on_the_trees_harness_interpreter(
    vf: Any, tree: Tree, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The checker needs PyYAML; the tree's harness environment has it, whatever ``venv`` holds."""
    (tree.root / "venv" / "bin").mkdir(parents=True)
    (tree.root / "venv" / "bin" / "python").write_text("")
    cmds: list[list[str]] = []

    def run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(vf.subprocess, "run", run)
    monkeypatch.setattr(vf.change_set, "paths", lambda: ["a.py"])
    assert vf.main(["--doc-drift"]) == 0
    assert [cmd[0] for cmd in cmds] == [str(tree.root / ".sph" / "venv" / "bin" / "python")]


def test_commit_fails_on_doc_drift_without_the_harness_environment(
    vf: Any, tree: Tree, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The doc-drift check fails with the message; the project's checks do not start."""
    Path(_python(tree)).unlink()
    _changes(vf, monkeypatch, SOURCE)
    assert vf.main(["--commit"]) == 1
    assert tree.calls() == []
    err = capsys.readouterr().err.splitlines()
    assert err[-3:] == [
        f"[doc-drift] {harness_missing(tree.root)}",
        "[doc-drift] FAIL",
        "[verify] FAIL (doc drift; no test was run)",
    ]


def test_the_checker_is_given_the_tree_and_the_branch(vf: Any, tree: Tree) -> None:
    cmd = vf._doc_drift_cmd("python", ["a.py"], "feature")
    assert cmd[1:] == [
        str(HARNESS_SCRIPTS / "check_doc_drift.py"),
        "--repo-root",
        str(tree.root),
        "--branch",
        "feature",
        "--paths",
        "a.py",
    ]
    assert "--branch" not in vf._doc_drift_cmd("python", ["a.py"], None)


# --------------------------------------------------------------------------- #
# The two checks alone, for CI
# --------------------------------------------------------------------------- #


def test_lane_check_forwards_the_branch_and_runs_no_command(
    vf: Any, tree: Tree, monkeypatch: pytest.MonkeyPatch
) -> None:
    branch = SAMPLE_NAMES.branch(45)
    seen: list[Any] = []

    def lane(branch_override: Any = None) -> int:
        seen.append(branch_override)
        return 1

    monkeypatch.setattr(vf.lane_check, "run", lane)
    assert vf.main(["--lane-check", "--branch", branch]) == 1
    assert vf.main(["--lane-check"]) == 1
    assert seen == [branch, None]
    assert tree.calls() == []


def test_doc_drift_checks_the_tracked_change_set_with_the_branch(
    vf: Any, tree: Tree, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    _docs(tree)
    monkeypatch.setattr(vf.change_set, "paths", lambda: [SOURCE])
    assert vf.main(["--doc-drift", "--branch", "feature"]) == 1
    out = capfd.readouterr().out
    assert f"--branch feature --paths {SOURCE}" in out.splitlines()[0]
    assert f"stale: {DOC}" in out
    assert out.splitlines()[-1] == "[doc-drift] FAIL (exit 1)"


def test_doc_drift_passes_a_clean_change_set(
    vf: Any, tree: Tree, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    _docs(tree)
    monkeypatch.setattr(vf.change_set, "paths", lambda: [SOURCE, DOC])
    assert vf.main(["--doc-drift"]) == 0
    assert capfd.readouterr().out.splitlines()[-1] == "[doc-drift] PASS"


def test_doc_drift_fails_closed_when_git_cannot_give_the_change_set(
    vf: Any, tree: Tree, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(vf.change_set, "paths", lambda: None)
    assert vf.main(["--doc-drift"]) == 1
    assert "[doc-drift] FAIL (the change set could not be computed: git failure)" in capsys.readouterr().out


def test_doc_drift_without_the_harness_environment_exits_2(
    vf: Any, tree: Tree, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The run cannot start: the message, exit 2."""
    (tree.root / ".sph" / "venv" / "bin" / "python").unlink()
    monkeypatch.setattr(vf.change_set, "paths", lambda: [SOURCE])
    assert vf.main(["--doc-drift"]) == 2
    out, err = capsys.readouterr()
    assert err == f"{harness_missing(tree.root)}\n"
    assert out == ""


# --------------------------------------------------------------------------- #
# All of the harness's tests, measured (CI's SPH Harness tests job)
# --------------------------------------------------------------------------- #


FLOOR_FILE = "SPHarness/scripts/coverage.ini"
# The harness's own pytest settings, the tree's root kept as pytest's root directory.
SETTINGS = ["-c", "SPHarness/pytest.ini", "--rootdir=."]
PYTEST_RERUN = (
    "[harness] rerun the failing ones: python SPHarness/scripts/verify.py --quick <their node ids>; "
    "debug one: .sph/venv/bin/python -m pytest <node id> --confcutdir=SPHarness/tests"
)


def _floor(tree: Tree, text: str = "[harness]\nfloor = 98.50\n") -> None:
    path = tree.root / FLOOR_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _python(tree: Tree) -> str:
    return str(tree.root / ".sph" / "venv" / "bin" / "python")


def _copy_rerun(tree: Tree, directory: str) -> str:
    return (
        f"[harness] run in a copy of SPHarness/ alone; rerun one there: cd {directory} && {_python(tree)} -m pytest "
        "<node id> --confcutdir=SPHarness/tests"
    )


def _runs(run: _Pytest) -> tuple[str, str]:
    """The directories of the two runs of the harness's tests."""
    first, second = (kwargs["cwd"] for cmd, kwargs in run.calls if cmd[2] == "pytest")
    return first, second


def test_the_first_run_is_in_a_copy_of_the_harness_alone(
    vf: Any, tree: Tree, fake_pytest: _Pytest, tmp_path: Path
) -> None:
    """The copy of the checked tree's ``SPHarness/``, without what is not the harness's; the directory goes
    once the run passed. The tree is as it was. A link is copied as it is: one that leads nowhere, such as an editor's
    lock file, stops no run."""
    for name in (
        "SPHarness/tests/test_a.py",
        "SPHarness/tests/__pycache__/test_a.pyc",
        "SPHarness/.pytest_cache/x",
        "SPHarness/.git",
        "README.md",
    ):
        path = tree.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")
    (tree.root / "SPHarness" / "tests" / ".#test_a.py").symlink_to("user@host.1234")
    assert vf.main(["--harness-tests"]) == 0
    assert fake_pytest.held[0] == [
        "SPHarness",
        "SPHarness/scripts",
        "SPHarness/scripts/coverage.ini",
        "SPHarness/tests",
        "SPHarness/tests/.#test_a.py",
        "SPHarness/tests/test_a.py",
    ]
    first, second = _runs(fake_pytest)
    assert second == str(tree.root)
    assert Path(first).parent == tmp_path.resolve()  # the temporary directory of the test
    assert not Path(first).exists()
    assert (tree.root / "SPHarness" / "tests" / "__pycache__").is_dir()


@pytest.mark.parametrize(
    ("code", "checks", "expected"), [(0, 0, 0), (1, 0, 1), (2, 1, 2), (0, 1, 1), (0, 5, 5), (5, 5, 5)]
)
def test_the_second_run_is_the_project_checks_in_the_tree_whatever_the_first_gave(
    vf: Any,
    tree: Tree,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    code: int,
    checks: int,
    expected: int,
) -> None:
    """Not measured; the exit code is the first that is not 0; a red second run keeps today's line."""
    _floor(tree)
    run = _Pytest(tree, code, checks=checks)
    monkeypatch.setattr(vf.subprocess, "run", run)
    assert vf.main(["--harness-tests"]) == expected
    second, kwargs = run.calls[-1]
    assert second == [
        *(_python(tree), "-m", "pytest", "SPHarness/tests", *SETTINGS, "--confcutdir=SPHarness/tests"),
        *("-n", "auto", "-m", "project_check"),
    ]
    assert kwargs["cwd"] == str(tree.root)
    lines = capsys.readouterr().out.splitlines()
    assert (PYTEST_RERUN in lines) is bool(checks)
    assert (_copy_rerun(tree, _runs(run)[0]) in lines) is bool(code)


@pytest.mark.parametrize("code", [1, 2, 5])
def test_a_red_measured_run_keeps_its_code_and_checks_no_floor(
    vf: Any, tree: Tree, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], code: int
) -> None:
    _floor(tree)
    run = _Pytest(tree, code)
    monkeypatch.setattr(vf.subprocess, "run", run)
    assert vf.main(["--harness-tests"]) == code
    [(cmd, kwargs), (second, _)] = run.calls
    assert "project_check" in second
    assert cmd == [
        _python(tree),
        "-m",
        "pytest",
        "SPHarness/tests",
        *SETTINGS,
        "--confcutdir=SPHarness/tests",
        "-n",
        "auto",
        "--cov=SPHarness/scripts",
        "--cov-config=SPHarness/scripts/coverage.ini",
    ]
    # The environment this process received, nothing of the project's added.
    assert kwargs.get("env") is None
    out = capsys.readouterr().out
    assert _copy_rerun(tree, kwargs["cwd"]) in out.splitlines()
    assert Path(kwargs["cwd"], FLOOR_FILE).is_file()  # kept, to rerun a test there
    assert "coverage of SPHarness/scripts" not in out


@pytest.mark.parametrize(
    ("total", "floor", "code", "line"),
    [
        ("98.6789", "98.50", 0, "[harness] coverage of SPHarness/scripts: 98.67 % (floor 98.50 %)"),
        ("98.5000", "98.50", 0, "[harness] coverage of SPHarness/scripts: 98.50 % (floor 98.50 %)"),
        ("99.0099", "98.50", 0, "[harness] coverage of SPHarness/scripts: 99.00 % (floor 98.50 %)"),
        ("98.4999", "98.50", 1, "[harness] FAIL (coverage of SPHarness/scripts 98.49 % is below the floor 98.50 %)"),
        (
            "99.0100",
            "98.50",
            1,
            "[harness] FAIL (coverage of SPHarness/scripts 99.01 % is more than 0.5 point above the floor 98.50 %: "
            "set floor = 99.01 in SPHarness/scripts/coverage.ini)",
        ),
        ("100.0000", "100.00", 0, "[harness] coverage of SPHarness/scripts: 100.00 % (floor 100.00 %)"),
    ],
)
def test_a_green_measured_run_checks_the_floor(
    vf: Any,
    tree: Tree,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    total: str,
    floor: str,
    code: int,
    line: str,
) -> None:
    """The total read at four decimals, rounded down to two, held in a band of 0.5 point above the floor. It is
    read in the copy, which a figure outside the band keeps."""
    _floor(tree, f"[run]\nsource = SPHarness/scripts\n\n[harness]\nfloor = {floor}\n")
    run = _Pytest(tree, total=f"{total}\n")
    monkeypatch.setattr(vf.subprocess, "run", run)
    assert vf.main(["--harness-tests"]) == code
    assert run.cmds()[1] == [
        _python(tree),
        "-m",
        "coverage",
        "report",
        "--rcfile=SPHarness/scripts/coverage.ini",
        "--format=total",
        "--precision=4",
    ]
    copy, _ = _runs(run)
    assert run.calls[1][1]["cwd"] == copy
    lines = capsys.readouterr().out.splitlines()
    after = lines[lines.index(line) + 1]
    assert (after == _copy_rerun(tree, copy)) is bool(code)
    assert Path(copy).exists() is bool(code)


@pytest.mark.parametrize(("total", "total_code"), [("98.6", 1), ("not a number", 0), ("", 0)])
def test_an_unreadable_total_fails(
    vf: Any,
    tree: Tree,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    total: str,
    total_code: int,
) -> None:
    _floor(tree)
    monkeypatch.setattr(vf.subprocess, "run", _Pytest(tree, total=total, total_code=total_code))
    assert vf.main(["--harness-tests"]) == 1
    out = capsys.readouterr().out
    assert "\n[harness] FAIL (the coverage total of SPHarness/scripts could not be read: " in out


@pytest.mark.parametrize(
    ("text", "why"),
    [
        (None, "cannot be read"),
        ("[run]\nsource = x\n", "[harness] floor is not set"),
        ("[harness]\nfloor = high\n", "[harness] floor is not a percentage with two decimals: 'high'"),
        ("[harness]\nfloor = 98.5\n", "[harness] floor is not a percentage with two decimals: '98.5'"),
        ("[harness]\nfloor = 100.01\n", "[harness] floor is not a percentage with two decimals: '100.01'"),
        ("not an ini", "cannot be read"),
    ],
)
def test_a_bad_floor_exits_2_before_any_run(
    vf: Any,
    tree: Tree,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    text: str | None,
    why: str,
) -> None:
    if text is not None:
        _floor(tree, text)
    run = _Pytest(tree)
    monkeypatch.setattr(vf.subprocess, "run", run)
    assert vf.main(["--harness-tests"]) == 2
    assert run.calls == []
    err = capsys.readouterr().err
    assert err.startswith(f"error: {tree.root / FLOOR_FILE}: ")
    assert why in err


def test_harness_tests_without_the_harness_environment_exit_2(
    vf: Any, tree: Tree, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """No fallback to the running interpreter."""
    (tree.root / ".sph" / "venv" / "bin" / "python").unlink()
    _floor(tree)
    run = _Pytest(tree)
    monkeypatch.setattr(vf.subprocess, "run", run)
    assert vf.main(["--harness-tests"]) == 2
    assert run.calls == []
    assert capsys.readouterr().err == f"{harness_missing(tree.root)}\n"


# --------------------------------------------------------------------------- #
# --harness-checks
# --------------------------------------------------------------------------- #

LINTED = ["check", "format", "mypy"]


def test_the_harness_checks_run_then_its_tests(
    vf: Any, tree: Tree, fake_pytest: _Pytest, capfd: pytest.CaptureFixture[str]
) -> None:
    """On the harness's environment, from the directory that holds ``SPHarness/``. Ruff finds the settings closest to a
    file by itself; mypy is given its own."""
    assert vf.main(["--harness-checks"]) == 0
    assert tree.order() == [*LINTED, "harness", "project checks"]
    python = _python(tree)
    assert [(cmd, kwargs["cwd"]) for cmd, kwargs in fake_pytest.calls[:3]] == [
        ([python, "-m", "ruff", "check", "SPHarness"], str(tree.root)),
        ([python, "-m", "ruff", "format", "--check", "SPHarness"], str(tree.root)),
        ([python, "-m", "mypy", "--config-file", "SPHarness/mypy.ini", "SPHarness"], str(tree.root)),
    ]
    assert _last(capfd) == ["[verify] PASS"]


@pytest.mark.parametrize(
    ("red", "what"),
    [({"check"}, "lint"), ({"format"}, "format"), ({"mypy"}, "types"), ({"check", "mypy"}, "lint, types")],
)
def test_a_red_harness_check_stops_before_its_tests(
    vf: Any, tree: Tree, fake_pytest: _Pytest, capfd: pytest.CaptureFixture[str], red: set[str], what: str
) -> None:
    """The three run whatever the first gives."""
    fake_pytest.red = red
    assert vf.main(["--harness-checks"]) == 1
    assert tree.order() == LINTED
    assert _last(capfd) == [f"[verify] FAIL ({what}; no test was run)"]


@pytest.mark.parametrize(("code", "checks"), [(1, 0), (0, 1), (5, 0)])
def test_a_red_harness_test_run_fails_the_harness_checks(
    vf: Any, tree: Tree, fake_pytest: _Pytest, capfd: pytest.CaptureFixture[str], code: int, checks: int
) -> None:
    """1, whatever pytest's code."""
    fake_pytest.code, fake_pytest.checks = code, checks
    assert vf.main(["--harness-checks"]) == 1
    assert _last(capfd) == ["[verify] FAIL (harness tests)"]


@pytest.mark.parametrize("missing", [{"ruff"}, {"mypy"}, {"ruff", "mypy"}])
def test_a_missing_tool_stops_the_harness_checks_with_the_command(
    vf: Any, submodule: Tree, fake_pytest: _Pytest, capfd: pytest.CaptureFixture[str], missing: set[str]
) -> None:
    """Before any check: none is skipped. Nothing was checked, so nothing is said of the tests that were not run."""
    fake_pytest.missing = missing
    assert vf.main(["--harness-checks"]) == 2
    assert submodule.calls() == []
    out, err = capfd.readouterr()
    names = " and ".join(tool for tool in ("ruff", "mypy") if tool in missing)
    assert (out, err) == (
        "",
        f"error: {names} missing from the harness's environment — run: "
        "python3 SPHarness/scripts/harness_env.py --setup --lint\n",
    )


def test_the_harness_checks_without_the_environment_exit_2(
    vf: Any, tree: Tree, fake_pytest: _Pytest, capfd: pytest.CaptureFixture[str]
) -> None:
    (tree.root / ".sph" / "venv" / "bin" / "python").unlink()
    assert vf.main(["--harness-checks"]) == 2
    assert fake_pytest.calls == []
    assert capfd.readouterr() == ("", f"{harness_missing(tree.root)}\n")


def test_the_harness_checks_with_a_bad_floor_exit_2(
    vf: Any, tree: Tree, fake_pytest: _Pytest, capfd: pytest.CaptureFixture[str]
) -> None:
    _floor(tree, "")
    assert vf.main(["--harness-checks"]) == 2
    assert tree.order() == LINTED
    assert "[harness] floor is not set" in capfd.readouterr().err


# --------------------------------------------------------------------------- #
# The harness's coverage settings
# --------------------------------------------------------------------------- #


def test_the_coverage_settings_measure_the_harness_with_its_children() -> None:
    import configparser

    text = (HARNESS_SCRIPTS / "coverage.ini").read_text(encoding="utf-8")
    settings = configparser.ConfigParser()
    settings.read_string(text)
    assert settings["run"]["source"] == "SPHarness/scripts"
    assert settings["run"]["patch"] == "subprocess"
    assert settings["run"]["data_file"].startswith(".sph/coverage/")
    assert re.fullmatch(r"\d{2,3}\.\d{2}", settings["harness"]["floor"])
    # The floor is verify.py's alone: neither coverage nor pytest-cov fails the run.
    assert [section for section in settings.sections() if "fail_under" in settings[section]] == []


@pytest.mark.parametrize("mode", ["--harness-tests", "--harness-checks"])
def test_the_harness_modes_are_in_the_manual(mode: str) -> None:
    result = subprocess.run(
        [sys.executable, "-S", str(HARNESS_SCRIPTS / "verify.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert mode in result.stdout
    import verify  # type: ignore[import-not-found]

    assert mode in (verify.__doc__ or "")


def test_the_harness_tests_path_and_flag_have_one_definition() -> None:
    """``verify.py`` takes them from gate_helpers."""
    import gate_helpers  # type: ignore[import-not-found]
    import verify  # type: ignore[import-not-found]

    assert (verify.HARNESS_TESTS, verify.HARNESS_CONFCUTDIR) == ("SPHarness/tests", "--confcutdir=SPHarness/tests")
    assert verify.HARNESS_TESTS is gate_helpers.HARNESS_TESTS
    assert verify.HARNESS_CONFCUTDIR is gate_helpers.HARNESS_CONFCUTDIR
    assert '"SPHarness/tests"' not in (HARNESS_SCRIPTS / "verify.py").read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# The harness as a submodule
# --------------------------------------------------------------------------- #

PROJECT_CHECKS = ["SPHarness/tests", "-m", "project_check", *SETTINGS, "--confcutdir=SPHarness/tests", "-n", "auto"]
WHY = "SPHarness/ is a submodule: its own tests run in its repository"


@pytest.fixture
def submodule(tree: Tree) -> Tree:
    """``tree``, a repository whose index records its ``SPHarness`` as a submodule."""
    entry = f"160000,{'a' * 40},SPHarness"
    for args in (["init", "-q"], ["update-index", "--add", "--cacheinfo", entry]):
        subprocess.run(["git", "-C", str(tree.root), *args], check=True)
    return tree


@pytest.mark.parametrize("code", [0, 1])
def test_with_a_submodule_the_harness_tests_are_the_project_checks(
    vf: Any, submodule: Tree, fake_pytest: _Pytest, capfd: pytest.CaptureFixture[str], code: int
) -> None:
    """In the tree, with no copy alone and no floor, not even a readable one."""
    _floor(submodule, "")
    fake_pytest.checks = code
    assert vf.main(["--harness-tests"]) == code
    assert fake_pytest.cmds() == [[_python(submodule), "-m", "pytest", *PROJECT_CHECKS]]
    assert fake_pytest.calls[0][1]["cwd"] == str(submodule.root)
    assert f"[harness] running the project checks only ({WHY})" in capfd.readouterr().out.splitlines()


NOT_THERE = (
    "[verify] the harness's own tests were not run (SPHarness/ is a submodule); run them here: "
    "python SPHarness/scripts/verify.py --quick SPHarness/tests"
)


@pytest.mark.parametrize(("red", "checks"), [(set(), 0), (set(), 1), ({"check"}, 0)])
def test_with_a_submodule_the_harness_checks_say_the_tests_they_do_not_run(
    vf: Any,
    submodule: Tree,
    fake_pytest: _Pytest,
    capfd: pytest.CaptureFixture[str],
    red: set[str],
    checks: int,
) -> None:
    """A green answer must not read as "the harness is good"; the last line, after the verdict, red or green."""
    fake_pytest.red, fake_pytest.checks = red, checks
    assert vf.main(["--harness-checks"]) == int(bool(red or checks))
    assert submodule.order() == [*LINTED, *([] if red else ["project checks"])]
    verdict, last = _last(capfd, 2)
    assert verdict.startswith("[verify] FAIL" if red or checks else "[verify] PASS")
    assert last == NOT_THERE


@pytest.mark.parametrize("around", [True, False], ids=["a directory", "alone"])
def test_without_a_submodule_the_harness_checks_say_nothing_more(
    vf: Any, tree: Tree, fake_pytest: _Pytest, capfd: pytest.CaptureFixture[str], around: bool
) -> None:
    """Alone: its own repository in ``SPHarness/``, and none around."""
    subprocess.run(["git", "init", "-q", str(tree.root if around else tree.root / "SPHarness")], check=True)
    assert vf.main(["--harness-checks"]) == 0
    assert "were not run" not in capfd.readouterr().err


def test_with_a_submodule_the_full_run_ends_on_the_project_checks(
    vf: Any, submodule: Tree, fake_pytest: _Pytest, capfd: pytest.CaptureFixture[str]
) -> None:
    assert vf.main(["--full"]) == 0
    assert submodule.order() == ["check", "test-all", "project checks"]
    assert WHY in capfd.readouterr().out


@pytest.mark.parametrize(
    ("changed", "runs"),
    [
        (["SPHarness"], True),
        (["docs/product/a.md"], True),  # with a directory, the modules that read the code docs
        ([f"{SAMPLE_TESTS}/test_x.py"], False),
    ],
)
def test_with_a_submodule_the_pre_commit_run_starts_the_project_checks_the_change_set_calls_for(
    vf: Any,
    submodule: Tree,
    fake_pytest: _Pytest,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    changed: list[str],
    runs: bool,
) -> None:
    _changes(vf, monkeypatch, *changed)
    for module in vf.harness_select.CODE_DOC_TESTS:
        write_step(submodule.root, module, "")
    assert vf.main(["--commit"]) == 0
    assert submodule.order() == ["check", "test-impacted", *(["project checks"] if runs else [])]
    assert fake_pytest.cmds() == ([[_python(submodule), "-m", "pytest", *PROJECT_CHECKS]] if runs else [])
    assert (WHY in capfd.readouterr().out) is runs


def test_with_a_submodule_the_quick_run_takes_the_tests_it_is_given(
    vf: Any, submodule: Tree, fake_pytest: _Pytest
) -> None:
    assert vf.main(["--quick", "SPHarness/tests/test_h.py"]) == 0
    assert fake_pytest.cmds()[0][3:4] == ["SPHarness/tests/test_h.py"]
    assert "project_check" not in fake_pytest.cmds()[0]

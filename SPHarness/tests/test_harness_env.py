"""``harness_env.py``: the harness's environment, its one rule and its setup.

The rule: the harness's interpreter of a tree is ``<tree>/.sph/venv/bin/python``.
``--setup`` builds the main checkout's ``.sph/venv`` and, in a worktree, links
the worktree's to it; here ``venv`` and ``pip`` are fakes, but for one real
build. The re-run helper puts a script that needs a package on that
interpreter.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from SPHarness.tests._paths import HARNESS_SCRIPTS
from SPHarness.tests._sample import Sample
from SPHarness.tests.conftest import harness_missing, write_harness_python

REQUIREMENTS = HARNESS_SCRIPTS / "requirements.txt"
LINT_REQUIREMENTS = HARNESS_SCRIPTS / "requirements-lint.txt"
VERSION_FILE = HARNESS_SCRIPTS / ".python-version"
SETUP = "python3 SPHarness/scripts/harness_env.py --setup"


@pytest.fixture
def he() -> Any:
    import harness_env  # type: ignore[import-not-found]

    return harness_env


# --------------------------------------------------------------------------- #
# The harness's dependencies and its minimum Python
# --------------------------------------------------------------------------- #


def _requirements(path: Path = REQUIREMENTS) -> dict[str, str]:
    pins: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            name, sep, version = line.partition("==")
            assert sep and version and name == name.strip(), f"not pinned with ==: {raw!r}"
            pins[name.lower()] = version
    return pins


def test_the_requirements_pin_the_harness_packages() -> None:
    """Coverage, for its ``patch = subprocess`` (7.10 or later); no testmon."""
    requirements = _requirements()
    assert set(requirements) == {"jinja2", "pyyaml", "pytest", "pytest-xdist", "pytest-cov", "coverage"}
    assert tuple(int(part) for part in requirements["coverage"].split(".")[:2]) >= (7, 10)


def test_the_lint_requirements_are_a_file_of_their_own() -> None:
    """A project that only uses the harness downloads neither."""
    assert set(_requirements(LINT_REQUIREMENTS)) == {"ruff", "mypy"}


def test_the_minimum_python_is_one_line(he: Any) -> None:
    assert VERSION_FILE.read_text(encoding="utf-8") == "3.14\n"
    assert he.minimum() == (3, 14)


def test_no_harness_script_writes_the_version_again() -> None:
    """The version file is the one place: no harness script holds a ``3.<minor>`` version literal of its own."""
    version = VERSION_FILE.read_text(encoding="utf-8").strip()
    pattern = re.compile(rf"(?<![\d.]){re.escape(version)}(?![\d])")
    hits = [
        f"{path.name}:{number}"
        for path in sorted(HARNESS_SCRIPTS.rglob("*.py"))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if pattern.search(line)
    ]
    assert hits == []


def test_any_python3_parses_the_module() -> None:
    """An older interpreter must reach the version check, not a ``SyntaxError``."""
    ast.parse((HARNESS_SCRIPTS / "harness_env.py").read_text(encoding="utf-8"), feature_version=(3, 8))


# --------------------------------------------------------------------------- #
# The rule and the missing-environment message
# --------------------------------------------------------------------------- #


def test_the_rule_is_the_trees_sph_venv(he: Any, tmp_path: Path) -> None:
    assert he.interpreter(tmp_path) == tmp_path / ".sph" / "venv" / "bin" / "python"


def test_a_missing_interpreter_raises_the_message(he: Any, tmp_path: Path) -> None:
    with pytest.raises(he.Missing) as caught:
        he.python(tmp_path)
    assert str(caught.value) == harness_missing(tmp_path)
    assert he.missing_message(tmp_path) == str(caught.value)


def test_a_present_interpreter_is_returned(he: Any, tmp_path: Path) -> None:
    python = write_harness_python(tmp_path, "#!/bin/sh\nexit 0\n")
    assert he.python(tmp_path) == str(python)


def test_a_dangling_link_is_missing(he: Any, tmp_path: Path) -> None:
    venv = tmp_path / ".sph" / "venv"
    venv.parent.mkdir(parents=True)
    venv.symlink_to(tmp_path / "gone")
    with pytest.raises(he.Missing):
        he.python(tmp_path)


# --------------------------------------------------------------------------- #
# The setup
# --------------------------------------------------------------------------- #


class Fakes:
    """``venv`` and ``pip``: each records its call; ``venv`` makes the interpreter, ``fail`` names the one that fails."""

    def __init__(self, he: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[list[str]] = []
        self.fail: str | None = None
        real = subprocess.run

        def run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
            if cmd[0] == "git":
                return real(cmd, *args, **kwargs)
            self.calls.append([str(part) for part in cmd])
            kind = "venv" if cmd[1:3] == ["-m", "venv"] else "pip" if cmd[1:3] == ["-m", "pip"] else None
            assert kind is not None, cmd
            if kind == self.fail:
                return subprocess.CompletedProcess(cmd, 1)
            if kind == "venv":
                write_harness_python(Path(cmd[-1]).parents[1], "#!/bin/sh\nexit 0\n")
            return subprocess.CompletedProcess(cmd, 0)

        monkeypatch.setattr(he.subprocess, "run", run)
        monkeypatch.setattr(he, "_running", lambda: (3, 14))


@pytest.fixture
def fakes(he: Any, monkeypatch: pytest.MonkeyPatch) -> Fakes:
    return Fakes(he, monkeypatch)


def _requirements_file(tree: Path) -> Path:
    path = tree / "SPHarness" / "scripts" / "requirements.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("jinja2==3.1.6\n", encoding="utf-8")
    return path


def test_the_setup_builds_the_main_checkouts_environment(
    he: Any, fakes: Fakes, sample: Sample, capsys: pytest.CaptureFixture[str]
) -> None:
    requirements = _requirements_file(sample.main)
    assert he.setup(sample.main) == 0
    venv = sample.main / ".sph" / "venv"
    assert fakes.calls == [
        [sys.executable, "-m", "venv", str(venv)],
        [str(venv / "bin" / "python"), "-m", "pip", "install", "--disable-pip-version-check", "-r", str(requirements)],
    ]
    assert not venv.is_symlink()
    assert f"the harness's environment is ready: {venv / 'bin' / 'python'}" in capsys.readouterr().out


def test_a_rerun_updates_without_building_again(he: Any, fakes: Fakes, sample: Sample) -> None:
    _requirements_file(sample.main)
    assert he.setup(sample.main) == 0
    fakes.calls.clear()
    assert he.setup(sample.main) == 0
    assert [call[1:3] for call in fakes.calls] == [["-m", "pip"]]


def test_in_a_worktree_the_setup_links_the_main_checkouts(
    he: Any, fakes: Fakes, sample: Sample, sample_worktree: Path
) -> None:
    """The main checkout's environment, built from the worktree's requirements; the worktree's a link to it."""
    requirements = _requirements_file(sample_worktree)
    assert he.setup(sample_worktree) == 0
    main_venv = sample.main / ".sph" / "venv"
    assert fakes.calls[0] == [sys.executable, "-m", "venv", str(main_venv)]
    assert fakes.calls[1][-1] == str(requirements)
    link = sample_worktree / ".sph" / "venv"
    assert link.is_symlink() and link.resolve() == main_venv.resolve()
    assert he.python(sample_worktree) == str(link / "bin" / "python")
    fakes.calls.clear()
    assert he.setup(sample_worktree) == 0, "a link already there is the setup's own"
    assert [call[1:3] for call in fakes.calls] == [["-m", "pip"]]


@pytest.mark.parametrize("foreign", ["directory", "other-link"])
def test_a_foreign_environment_in_the_worktree_is_refused(
    he: Any,
    fakes: Fakes,
    sample: Sample,
    sample_worktree: Path,
    foreign: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _requirements_file(sample_worktree)
    venv = sample_worktree / ".sph" / "venv"
    if foreign == "directory":
        venv.mkdir(parents=True)
    else:
        venv.parent.mkdir(parents=True, exist_ok=True)
        venv.symlink_to(sample.root / "elsewhere")
    assert he.setup(sample_worktree) == 1
    assert fakes.calls == []
    [line] = capsys.readouterr().err.splitlines()
    assert str(venv) in line and str(sample.main / ".sph" / "venv") in line


def test_an_environment_without_its_interpreter_is_built_again(he: Any, fakes: Fakes, sample: Sample) -> None:
    """Its base Python gone, ``bin/python`` dangles; ``venv`` over it would keep the dangling link."""
    _requirements_file(sample.main)
    venv = sample.main / ".sph" / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to(sample.root / "gone-python")
    assert he.setup(sample.main) == 0
    assert fakes.calls[0] == [sys.executable, "-m", "venv", "--clear", str(venv)]


def test_the_build_says_its_steps_on_stderr_only(
    he: Any, fakes: Fakes, sample: Sample, sample_worktree: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``build`` is the setup without its last line: a caller that prints JSON on stdout can run it."""
    _requirements_file(sample_worktree)
    assert he.build(sample_worktree) is None
    out, err = capsys.readouterr()
    assert out == ""
    assert f"linked: {sample_worktree / '.sph' / 'venv'} -> {sample.main / '.sph' / 'venv'}" in err.splitlines()


@pytest.mark.real_harness_build
def test_ensure_builds_only_a_missing_environment(he: Any, fakes: Fakes, sample: Sample, sample_worktree: Path) -> None:
    """The setup builds the environment it needs, once."""
    _requirements_file(sample_worktree)
    assert he.ensure(sample_worktree) is None
    assert [call[1:3] for call in fakes.calls] == [["-m", "venv"], ["-m", "pip"]]
    fakes.calls.clear()
    assert he.ensure(sample_worktree) is None
    assert fakes.calls == []


@pytest.mark.real_harness_build
def test_ensure_returns_the_cause_of_a_failed_build(he: Any, fakes: Fakes, sample: Sample) -> None:
    _requirements_file(sample.main)
    fakes.fail = "pip"
    problem = he.ensure(sample.main)
    assert problem is not None and problem.startswith("pip failed (exit 1)")


def test_an_older_interpreter_is_refused(
    he: Any, fakes: Fakes, sample: Sample, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _requirements_file(sample.main)
    monkeypatch.setattr(he, "_running", lambda: (3, 12))
    assert he.setup(sample.main) == 1
    assert fakes.calls == []
    [line] = capsys.readouterr().err.splitlines()
    assert "3.14" in line and "3.12" in line


def test_lint_adds_the_second_file(he: Any, fakes: Fakes, sample: Sample) -> None:
    """In the same environment, in one install; the setup alone never installs it."""
    requirements = _requirements_file(sample.main)
    assert he.setup(sample.main, lint=True) == 0
    assert fakes.calls[-1][-4:] == ["-r", str(requirements), "-r", str(requirements.with_name("requirements-lint.txt"))]
    assert he.setup(sample.main) == 0
    assert not any("requirements-lint" in part for part in fakes.calls[-1])


def test_the_harness_alone_gets_its_environment_beside_it(
    he: Any, fakes: Fakes, sample: Sample, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Its repository checked out as ``SPHarness`` in a directory that is no repository, as a CI does."""
    alone = tmp_path_factory.mktemp("alone")
    _requirements_file(alone)
    sample.git("init", "-q", str(alone / "SPHarness"))
    assert he.setup(alone) == 0
    assert fakes.calls[0] == [sys.executable, "-m", "venv", str(alone / ".sph" / "venv")]
    assert he.python(alone) == str(alone / ".sph" / "venv" / "bin" / "python")
    assert not (alone / ".sph" / "venv").is_symlink()


@pytest.mark.parametrize("where", ["tree", "above"])
def test_a_lost_repository_around_the_submodule_is_refused(
    he: Any, fakes: Fakes, tmp_path: Path, where: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A worktree whose main checkout is gone holds a ``SPHarness/`` with its own repository too: it is not the harness
    alone."""
    tree = tmp_path / "tree"
    (_requirements_file(tree).parents[1] / ".git").write_text("gitdir: ../nowhere\n", encoding="utf-8")
    ((tree if where == "tree" else tmp_path) / ".git").write_text("gitdir: /nowhere/at/all\n", encoding="utf-8")
    assert he.setup(tree) == 1
    assert fakes.calls == []
    [line] = capsys.readouterr().err.splitlines()
    assert "main checkout" in line and str(tree) in line


def test_an_unknown_main_checkout_is_refused(
    he: Any, fakes: Fakes, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _requirements_file(tmp_path)
    assert he.setup(tmp_path) == 1
    assert fakes.calls == []
    [line] = capsys.readouterr().err.splitlines()
    assert "main checkout" in line and str(tmp_path) in line


@pytest.mark.parametrize("step", ["venv", "pip"])
def test_a_failed_step_is_refused(
    he: Any, fakes: Fakes, sample: Sample, step: str, capsys: pytest.CaptureFixture[str]
) -> None:
    _requirements_file(sample.main)
    fakes.fail = step
    assert he.setup(sample.main) == 1
    [line] = capsys.readouterr().err.splitlines()
    assert line.startswith("error: ") and step in line


def test_the_cli_sets_up_the_tree_it_belongs_to(he: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[Path, bool]] = []

    def setup(tree: Path, *, lint: bool) -> int:
        seen.append((tree, lint))
        return 0

    monkeypatch.setattr(he, "setup", setup)
    assert he.main(["--setup"]) == 0
    assert he.main(["--setup", "--lint"]) == 0
    assert [lint for _, lint in seen] == [False, True]
    assert {tree / "SPHarness" / "scripts" for tree, _ in seen} == {HARNESS_SCRIPTS}


@pytest.mark.parametrize("args", [[], ["--lint"]])
def test_the_cli_needs_a_mode(he: Any, args: list[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        he.main(args)
    assert caught.value.code == 2


def test_a_real_build(sample: Sample) -> None:
    """The real ``venv`` and ``pip``, offline: the main checkout's own copy of the module, an empty requirements
    file."""
    scripts = sample.main / "SPHarness" / "scripts"
    scripts.mkdir(parents=True)
    for name in ("harness_env.py", ".python-version", "project_settings.py"):
        shutil.copy2(HARNESS_SCRIPTS / name, scripts / name)
    (scripts / "requirements.txt").write_text("", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(scripts / "harness_env.py"), "--setup"],
        cwd=str(sample.main),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    python = sample.main / ".sph" / "venv" / "bin" / "python"
    assert os.access(python, os.X_OK)
    assert subprocess.run([str(python), "-m", "pip", "--version"], capture_output=True, check=False).returncode == 0


# --------------------------------------------------------------------------- #
# The re-run on the harness's interpreter
# --------------------------------------------------------------------------- #


class Exec(Exception):
    """``os.execv`` was called: the re-run."""


@pytest.fixture
def execs(he: Any, monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    calls: list[list[str]] = []

    def execv(path: str, argv: list[str]) -> None:
        calls.append([path, *argv])
        raise Exec

    monkeypatch.setattr(he.os, "execv", execv)
    monkeypatch.setattr(sys, "argv", ["SPHarness/scripts/tool.py", "--a", "b"])
    return calls


def test_a_package_that_imports_needs_no_rerun(he: Any, execs: list[list[str]], tmp_path: Path) -> None:
    write_harness_python(tmp_path, "#!/bin/sh\nexit 0\n")
    assert he.reach("json", tmp_path) is None
    assert execs == []


def test_a_missing_package_reruns_on_the_trees_interpreter(he: Any, execs: list[list[str]], tmp_path: Path) -> None:
    python = write_harness_python(tmp_path, "#!/bin/sh\nexit 0\n")
    with pytest.raises(Exec):
        he.reach("no_such_package_anywhere", tmp_path)
    assert execs == [[str(python), str(python), "SPHarness/scripts/tool.py", "--a", "b"]]


def test_with_no_interpreter_the_message_is_returned(he: Any, execs: list[list[str]], tmp_path: Path) -> None:
    assert he.reach("no_such_package_anywhere", tmp_path) == harness_missing(tmp_path)
    assert execs == []


def test_on_the_trees_interpreter_already_the_message_is_returned(
    he: Any, execs: list[list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No loop: the environment that lacks the package is the running one."""
    write_harness_python(tmp_path, "#!/bin/sh\nexit 0\n")
    monkeypatch.setattr(sys, "prefix", str(tmp_path / ".sph" / "venv"))
    assert he.reach("no_such_package_anywhere", tmp_path) == harness_missing(tmp_path)
    assert execs == []


def test_require_returns_when_the_package_imports(he: Any, execs: list[list[str]], tmp_path: Path) -> None:
    he.require("json", tmp_path)
    assert execs == []


def test_require_without_the_environment_says_it_and_exits_2(
    he: Any, execs: list[list[str]], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as caught:
        he.require("no_such_package_anywhere", tmp_path)
    assert caught.value.code == 2
    assert capsys.readouterr() == ("", harness_missing(tmp_path) + "\n")


@pytest.mark.parametrize(
    ("name", "explained"), [("jinja2", True), ("render_agents", False), (None, False)], ids=["package", "other", "none"]
)
def test_explain_names_the_environment_for_the_package_only(
    he: Any, tmp_path: Path, name: str | None, explained: bool
) -> None:
    """An ImportError of the package the re-run could not reach is the missing environment."""
    exc = ImportError("No module named x", name=name)
    assert he.explain(exc, "jinja2", tmp_path) == (harness_missing(tmp_path) if explained else str(exc))


@pytest.mark.parametrize("linked", [False, True])
def test_a_real_rerun_lands_on_the_environment_and_stops_there(tmp_path: Path, linked: bool) -> None:
    """A real venv without the package: the script re-runs once on it, through the worktree's link too, then
    says the message."""
    tree = tmp_path / "tree"
    scripts = tree / "SPHarness" / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy2(HARNESS_SCRIPTS / "harness_env.py", scripts / "harness_env.py")
    (scripts / "tool.py").write_text(
        "import sys\n"
        "import harness_env\n"
        "print('run on', sys.prefix, sys.argv[1:])\n"
        "missing = harness_env.reach('no_such_package_anywhere')\n"
        "print(missing)\n",
        encoding="utf-8",
    )
    built = tmp_path / "built" if linked else tree / ".sph" / "venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(built)], check=True)
    if linked:
        (tree / ".sph").mkdir()
        (tree / ".sph" / "venv").symlink_to(built)
    result = subprocess.run(
        [sys.executable, str(scripts / "tool.py"), "x"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert len(lines) == 3, lines
    assert Path(lines[1].split()[2]).resolve() == built.resolve()
    assert lines[1].endswith("['x']")
    assert lines[2] == harness_missing(tree)


# --------------------------------------------------------------------------- #
# The scripts that need a package
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="session")
def bare_python(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A real interpreter that imports neither ``jinja2`` nor ``yaml``: a venv without pip."""
    venv = tmp_path_factory.mktemp("bare") / "venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
    return venv / "bin" / "python"


def _harness_copy(root: Path) -> Path:
    """A tree holding a copy of the harness's scripts, and no ``.sph/venv``."""
    shutil.copytree(HARNESS_SCRIPTS, root / "SPHarness" / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    return root


@pytest.mark.parametrize("script", ["render_agents.py", "check_doc_drift.py"])
def test_run_without_the_package_or_the_environment_the_script_says_it(
    bare_python: Path, tmp_path: Path, script: str
) -> None:
    """The message, exit 2, no traceback: the re-run and the message come before the third-party import."""
    tree = _harness_copy(tmp_path / "tree")
    result = subprocess.run(
        [str(bare_python), str(tree / "SPHarness" / "scripts" / script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode, result.stdout) == (2, "")
    assert result.stderr == harness_missing(tree) + "\n"


def test_run_without_the_packages_or_the_environment_the_check_of_the_project_goes_on(
    bare_python: Path, harness_alone: Path
) -> None:
    """Its list is whole: the environment is missing, what needs it is skipped."""
    result = subprocess.run(
        [str(bare_python), "-B", str(harness_alone / "SPHarness" / "scripts" / "check_project.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode, result.stderr) == (1, "")
    lines = result.stdout.splitlines()
    assert f"missing: the harness's environment (.sph/venv) — run: {SETUP}" in lines
    assert [line.split(" — ")[0] for line in lines if line.startswith("skipped: ")][-3:-1] == [
        "skipped: the labels of the issue forms",
        "skipped: the agents",
    ]
    assert lines[-1].endswith(" missing")


@pytest.mark.parametrize("script", ["render_agents.py", "check_doc_drift.py", "check_project.py"])
def test_run_without_the_package_the_script_reruns_on_the_environment(
    bare_python: Path, tmp_path: Path, script: str
) -> None:
    tree = _harness_copy(tmp_path / "tree")
    log = tmp_path / "argv"
    write_harness_python(tree, f'#!/bin/sh\nprintf "%s\\n" "$@" > "{log}"\nexit 0\n')
    path = str(tree / "SPHarness" / "scripts" / script)
    result = subprocess.run([str(bare_python), path, "--a", "b"], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert log.read_text().splitlines() == [path, "--a", "b"]


@pytest.mark.parametrize(("module", "package"), [("render_agents", "jinja2"), ("check_doc_drift", "yaml")])
def test_imported_without_the_package_nothing_changes(
    module: str, package: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Imported as a module, the script neither re-runs nor exits: the ``ImportError`` is its caller's."""
    import harness_env  # type: ignore[import-not-found]

    monkeypatch.setattr(harness_env, "reach", lambda *_a, **_k: pytest.fail("no re-run on an import"))
    monkeypatch.setitem(sys.modules, package, None)
    monkeypatch.delitem(sys.modules, module, raising=False)
    with pytest.raises(ImportError):
        __import__(module)


def _reach(monkeypatch: pytest.MonkeyPatch, answer: str | None | type[Exception]) -> list[str]:
    """``harness_env.reach`` records its package and answers ``answer``, or raises it (the re-run)."""
    import harness_env  # type: ignore[import-not-found]

    asked: list[str] = []

    def reach(package: str, tree: Any = None) -> str | None:
        asked.append(package)
        if isinstance(answer, type):
            raise answer
        return answer

    monkeypatch.setattr(harness_env, "reach", reach)
    return asked


MISSING = "the harness's environment is missing: /x/.sph/venv/bin/python — run: " + SETUP


def _without_jinja2(monkeypatch: pytest.MonkeyPatch) -> None:
    """``import render_agents`` raises jinja2's ImportError, as when the re-run could not reach the environment."""
    monkeypatch.setitem(sys.modules, "jinja2", None)
    monkeypatch.delitem(sys.modules, "render_agents", raising=False)


def _next_step_argv(work_dir: Path) -> list[str]:
    return ["next_step.py", "--next-cmd", "create-plan", "--work-dir", str(work_dir), "--issue", "42", "--title", "T"]


def test_next_step_reruns_before_anything(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import next_step  # type: ignore[import-not-found]

    asked = _reach(monkeypatch, Exec)
    monkeypatch.setattr(next_step.task_names, "require_names", lambda *_a: pytest.fail("the re-run comes first"))
    monkeypatch.setattr(sys, "argv", _next_step_argv(tmp_path))
    with pytest.raises(Exec):
        next_step.main()
    assert asked == ["jinja2"]


def test_next_step_without_the_environment_warns_with_the_message_and_hands_off(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], sample_worktree: Path
) -> None:
    import json

    import harness_env  # type: ignore[import-not-found]
    import next_step  # type: ignore[import-not-found]

    _reach(monkeypatch, MISSING)
    _without_jinja2(monkeypatch)
    monkeypatch.setattr(sys, "argv", _next_step_argv(sample_worktree))
    with pytest.raises(SystemExit) as caught:
        next_step.main()
    assert caught.value.code == 0
    out, err = capsys.readouterr()
    [warning] = [line for line in err.splitlines() if "agent render failed" in line]
    assert warning.endswith(f"({harness_env.missing_message(harness_env.TREE)})")
    assert json.loads(out)["agent"] == "sph-create-plan"


def test_setup_task_builds_a_missing_environment_before_anything(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The build comes before the re-run and before anything is created; a failed one stops the
    setup with its JSON error, exit 1."""
    import json

    import harness_env  # type: ignore[import-not-found]
    import setup_task  # type: ignore[import-not-found]

    import utils  # type: ignore[import-not-found]

    order: list[str] = []
    asked = _reach(monkeypatch, Exec)

    def ensure(tree: Any = None) -> str | None:
        order.append("ensure")
        assert asked == [], "the build comes before the re-run"
        return "pip failed (exit 1): pip install"

    monkeypatch.setattr(harness_env, "ensure", ensure)
    monkeypatch.setattr(utils, "run", lambda *_a, **_k: pytest.fail("nothing is created"))
    monkeypatch.setattr(sys, "argv", ["setup_task.py", "42", "--no-worktree", "--title", "T"])
    with pytest.raises(SystemExit) as caught:
        setup_task.main()
    assert caught.value.code == 1
    assert order == ["ensure"] and asked == []
    out = json.loads(capsys.readouterr().out)
    assert out == {
        "error": "the harness's environment could not be built",
        "detail": "pip failed (exit 1): pip install",
    }


def test_setup_task_help_builds_nothing(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import harness_env  # type: ignore[import-not-found]
    import setup_task  # type: ignore[import-not-found]

    monkeypatch.setattr(harness_env, "ensure", lambda tree=None: pytest.fail("no build for --help"))
    monkeypatch.setattr(sys, "argv", ["setup_task.py", "--help"])
    with pytest.raises(SystemExit) as caught:
        setup_task.main()
    assert caught.value.code == 0
    assert capsys.readouterr().out.startswith("usage:")


def test_setup_task_reruns_before_anything(monkeypatch: pytest.MonkeyPatch) -> None:
    import setup_task  # type: ignore[import-not-found]

    import utils  # type: ignore[import-not-found]

    asked = _reach(monkeypatch, Exec)
    monkeypatch.setattr(utils, "run", lambda *_a, **_k: pytest.fail("the re-run comes first"))
    monkeypatch.setattr(sys, "argv", ["setup_task.py", "42", "--no-worktree", "--title", "T"])
    with pytest.raises(Exec):
        setup_task.main()
    assert asked == ["jinja2"]


def test_setup_task_without_the_environment_stops_before_anything(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    import setup_task  # type: ignore[import-not-found]

    import utils  # type: ignore[import-not-found]

    _reach(monkeypatch, MISSING)
    monkeypatch.setattr(utils, "run", lambda *_a, **_k: pytest.fail("nothing is created"))
    monkeypatch.setattr(sys, "argv", ["setup_task.py", "42", "--no-worktree", "--title", "T"])
    with pytest.raises(SystemExit) as caught:
        setup_task.main()
    assert caught.value.code == 1
    out = json.loads(capsys.readouterr().out)
    assert out == {"error": "the harness's environment is missing", "detail": MISSING}

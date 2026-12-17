"""``harness_select``: the harness tests a change set calls for, on sample trees.

Moved from the project's gate, testmon's part replaced by a static import
closure. Each tree is written under ``tmp_path``; the last tests read a copy
of the harness's own.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from SPHarness.tests._sample import SAMPLE_PREFIX, SAMPLE_PRODUCT
from SPHarness.tests.conftest import write_settings


@pytest.fixture
def hs() -> Any:
    import harness_select  # type: ignore[import-not-found]

    return harness_select


def _put(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def closure_tree(tmp_path: Path) -> Path:
    """A small ``SPHarness/scripts`` and ``SPHarness/tests`` for the closure's rule."""
    scripts = {
        "SPHarness/scripts/check_doc_drift.py": "import names\n",
        "SPHarness/scripts/runner.py": "import subprocess\nsubprocess.run(['python', 'check_doc_drift.py'])\n",
        "SPHarness/scripts/names.py": "X = 1\n",
        "SPHarness/scripts/task_names.py": "Y = 1\n",
        "SPHarness/scripts/finish_task.py": '"""Runs runner.py, says the docstring only."""\nimport task_names\n',
        "SPHarness/scripts/launchers/__init__.py": "",
        "SPHarness/scripts/launchers/sessions.py": "Z = 1\n",
        "SPHarness/scripts/launchers/claude.py": "from launchers import sessions\n",
        "SPHarness/scripts/other/sessions.py": "W = 1\n",
        "SPHarness/scripts/launch.py": "import subprocess\nsubprocess.run(['python', 'launchers/claude.py'])\n",
        "SPHarness/scripts/lonely.py": "V = 1\n",
    }
    tests = {
        "SPHarness/tests/__init__.py": "",
        "SPHarness/tests/test_gate.py": "SCRIPT = 'SPHarness/scripts/runner.py'\n",
        "SPHarness/tests/test_drift.py": "from pathlib import Path\nS = Path('x') / 'check_doc_drift.py'\n",
        "SPHarness/tests/test_names.py": "S = 'task_names.py'\n",
        "SPHarness/tests/test_docstring.py": '"""Runs runner.py."""\n# also check_doc_drift.py in a comment\nX = 1\n',
        "SPHarness/tests/test_launch.py": "S = 'launch.py'\n",
        "SPHarness/tests/test_sessions_dir.py": "from pathlib import Path\nS = Path('s') / 'launchers' / 'sessions.py'\n",
        "SPHarness/tests/test_sessions_bare.py": "S = 'sessions.py'\n",
        "SPHarness/tests/_runner.py": "SCRIPT = 'runner.py'\n",
        "SPHarness/tests/test_via_helper.py": "from SPHarness.tests._runner import SCRIPT\n",
        "SPHarness/tests/sub/__init__.py": "",
        "SPHarness/tests/sub/conftest.py": "SCRIPT = 'names.py'\n",
        "SPHarness/tests/sub/test_under_conftest.py": "X = 1\n",
        "SPHarness/tests/test_gone.py": "S = 'gone.py'\n",
        # A child process that imports the module by name.
        "SPHarness/tests/test_child_import.py": "CODE = 'import sys; from launchers import sessions; print(1)'\n",
        "SPHarness/tests/test_child_top.py": "CODE = 'import sys; import task_names'\n",
        # An import in the module's own code, in place of testmon.
        "SPHarness/tests/test_in_process.py": "def test_x():\n    import lonely\n",
        "SPHarness/tests/_imports_claude.py": "from launchers import claude\n",
        "SPHarness/tests/test_via_import_helper.py": "from SPHarness.tests import _imports_claude\n",
    }
    for rel, text in {**scripts, **tests}.items():
        _put(tmp_path, rel, text)
    return tmp_path


class TestClosure:
    """A change to a module selects the tests that run it, import it, or reach it through another script."""

    @staticmethod
    def _sel(hs: Any, root: Path, *changed: str) -> list[str]:
        return [p.removeprefix("SPHarness/tests/") for p in hs._closure_tests(list(changed), root)]

    def test_a_script_run_by_another_script(self, hs: Any, closure_tree: Path) -> None:
        """check_doc_drift.py is run by runner.py: the modules that run either are selected."""
        assert self._sel(hs, closure_tree, "SPHarness/scripts/check_doc_drift.py") == [
            "test_drift.py",
            "test_gate.py",
            "test_via_helper.py",
        ]

    def test_through_an_import(self, hs: Any, closure_tree: Path) -> None:
        """names.py is imported by check_doc_drift.py, which runner.py runs; a conftest that names it covers its
        directory."""
        assert self._sel(hs, closure_tree, "SPHarness/scripts/names.py") == [
            "sub/test_under_conftest.py",
            "test_drift.py",
            "test_gate.py",
            "test_via_helper.py",
        ]

    def test_names_py_does_not_match_task_names_py(self, hs: Any, closure_tree: Path) -> None:
        assert "test_names.py" not in self._sel(hs, closure_tree, "SPHarness/scripts/names.py")
        assert self._sel(hs, closure_tree, "SPHarness/scripts/task_names.py") == ["test_child_top.py", "test_names.py"]

    def test_from_a_package_import_a_module_is_an_edge(self, hs: Any, closure_tree: Path) -> None:
        """``from launchers import sessions`` (launchers/claude.py) is an edge to launchers/sessions.py."""
        assert self._sel(hs, closure_tree, "SPHarness/scripts/launchers/sessions.py") == [
            "test_child_import.py",
            "test_launch.py",
            "test_sessions_dir.py",
            "test_via_import_helper.py",
        ]

    def test_a_child_process_that_imports_the_module_by_name(self, hs: Any, closure_tree: Path) -> None:
        """``import <module>`` / ``from <package> import <module>`` in a string run as a child."""
        assert "test_child_import.py" in self._sel(hs, closure_tree, "SPHarness/scripts/launchers/sessions.py")
        assert "test_child_top.py" in self._sel(hs, closure_tree, "SPHarness/scripts/task_names.py")
        assert "test_child_top.py" not in self._sel(hs, closure_tree, "SPHarness/scripts/names.py")
        assert "test_child_import.py" not in self._sel(hs, closure_tree, "SPHarness/scripts/other/sessions.py")

    def test_a_package_init_reaches_the_scripts_that_import_its_submodules(self, hs: Any, closure_tree: Path) -> None:
        """``import a.b`` and ``from a.b import x`` run ``a/__init__.py`` too."""
        _put(closure_tree, "SPHarness/scripts/deep.py", "from launchers.sessions import Z\n")
        _put(closure_tree, "SPHarness/scripts/dotted.py", "import launchers.sessions\n")
        _put(closure_tree, "SPHarness/tests/test_deep.py", "S = 'deep.py'\n")
        _put(closure_tree, "SPHarness/tests/test_dotted.py", "S = 'dotted.py'\n")
        selected = self._sel(hs, closure_tree, "SPHarness/scripts/launchers/__init__.py")
        assert {"test_deep.py", "test_dotted.py"} <= set(selected)

    def test_a_shared_basename_needs_its_directory(self, hs: Any, closure_tree: Path) -> None:
        """``sessions.py`` is not unique: a bare name does not select, the name with its directory does."""
        assert "test_sessions_bare.py" not in self._sel(hs, closure_tree, "SPHarness/scripts/launchers/sessions.py")
        assert "test_sessions_dir.py" not in self._sel(hs, closure_tree, "SPHarness/scripts/other/sessions.py")

    def test_docstrings_and_comments_do_not_count(self, hs: Any, closure_tree: Path) -> None:
        assert "test_docstring.py" not in self._sel(hs, closure_tree, "SPHarness/scripts/check_doc_drift.py")
        # finish_task.py names runner.py in its docstring only: no edge.
        assert self._sel(hs, closure_tree, "SPHarness/scripts/runner.py") == ["test_gate.py", "test_via_helper.py"]

    def test_a_deleted_module_matches_by_its_own_name(self, hs: Any, closure_tree: Path) -> None:
        assert self._sel(hs, closure_tree, "SPHarness/scripts/gone.py") == ["test_gone.py"]

    def test_only_the_harness_scripts_python_modules_count(self, hs: Any, closure_tree: Path) -> None:
        assert (
            self._sel(
                hs, closure_tree, "SPHarness/tests/test_gate.py", "docs/x.md", "SPHarness/scripts/agent_templates/a.j2"
            )
            == []
        )

    def test_a_test_module_that_imports_the_script_in_its_own_code(self, hs: Any, closure_tree: Path) -> None:
        """An ``import`` anywhere in the module, run in-process, replaces testmon's selection."""
        assert self._sel(hs, closure_tree, "SPHarness/scripts/lonely.py") == ["test_in_process.py"]

    def test_a_helper_that_imports_a_reached_script_passes_it_on(self, hs: Any, closure_tree: Path) -> None:
        """``_imports_claude.py`` imports launchers/claude.py, which imports sessions.py."""
        assert "test_via_import_helper.py" in self._sel(hs, closure_tree, "SPHarness/scripts/launchers/claude.py")
        assert "test_via_import_helper.py" not in self._sel(hs, closure_tree, "SPHarness/scripts/lonely.py")

    def test_an_import_of_another_package_is_no_edge(self, hs: Any, closure_tree: Path) -> None:
        _put(
            closure_tree,
            "SPHarness/tests/test_stdlib.py",
            "import json\nfrom SPHarness.tests import _runner\nfrom . import x\n",
        )
        assert "test_stdlib.py" not in self._sel(hs, closure_tree, "SPHarness/scripts/lonely.py")

    def test_a_missing_tests_directory_selects_nothing(self, hs: Any, tmp_path: Path) -> None:
        _put(tmp_path, "SPHarness/scripts/a.py", "X = 1\n")
        assert hs._closure_tests(["SPHarness/scripts/a.py"], tmp_path) == []

    def test_an_unparsable_file_is_skipped(self, hs: Any, closure_tree: Path) -> None:
        _put(closure_tree, "SPHarness/scripts/broken.py", "def (:\n")
        _put(closure_tree, "SPHarness/tests/test_broken.py", "def (:\n")
        assert self._sel(hs, closure_tree, "SPHarness/scripts/lonely.py") == ["test_in_process.py"]


# --------------------------------------------------------------------------- #
# The selection
# --------------------------------------------------------------------------- #

GUARDS = [
    "SPHarness/tests/test_base_branch_guard.py",
    "SPHarness/tests/test_bricks.py",
    "SPHarness/tests/test_task_names.py",
    "SPHarness/tests/test_task_names_project.py",
]
TRACES = "SPHarness/tests/test_project_traces_project.py"


def _tree(root: Path, modules: int) -> Path:
    """``modules`` test modules under SPHarness/tests, the script guards among them."""
    for i in range(modules - len(GUARDS)):
        _put(root, f"SPHarness/tests/test_m{i}.py", "X = 1\n")
    for guard in GUARDS:
        _put(root, guard, "X = 1\n")
    _put(root, "SPHarness/tests/_helper.py", "X = 1\n")
    _put(root, "SPHarness/scripts/a.py", "X = 1\n")
    return root


@pytest.mark.parametrize(
    "paths",
    [
        ["SPHarness/scripts/worktree-setup.sh"],
        ["SPHarness/scripts/agent_templates/sph-implement-task.md.j2"],
        ["scripts/build.sh"],
        ["SPHarness/scripts/utils.py", "SPHarness/docs/overview.md"],
        # The non-Python factory files the old extra-tests table pinned.
        [".claude/commands/implement-task.md"],
        [".claude/settings.json"],
        [".sph/settings.json"],
        ["docs/project/rules.md"],
        ["CLAUDE.md"],
        ["build.cfg"],
    ],
    ids=lambda paths: paths[0],
)
def test_a_file_read_as_text_selects_all(hs: Any, tmp_path: Path, paths: list[str]) -> None:
    selection = hs.select(paths, _tree(tmp_path, 8))
    assert (selection.kind, selection.modules) == (hs.ALL, [])
    assert paths[-1] in selection.reason


CODE_DOC = "docs/product/concepts/x.md"


def _code_doc_tree(hs: Any, root: Path) -> Path:
    """A tree whose modules are the script guards, the ones that read the code docs, and enough others."""
    _tree(root, 16)
    for module in hs.CODE_DOC_TESTS:
        _put(root, module, "X = 1\n")
    return root


def test_a_changed_code_doc_selects_the_modules_that_read_the_code_docs(hs: Any, tmp_path: Path) -> None:
    """A product task's change set, its doc and its story included."""
    paths = [
        CODE_DOC,
        f"{SAMPLE_PRODUCT}/module.py",
        "tests/test_thing.py",
        f"docs/stories/{SAMPLE_PREFIX}-12.story.md",
    ]
    selection = hs.select(paths, _code_doc_tree(hs, tmp_path))
    assert (selection.kind, selection.modules) == (hs.MODULES, sorted(hs.CODE_DOC_TESTS))
    assert "code docs" in selection.reason
    assert "harness files" not in selection.reason


def test_a_code_doc_and_a_script_select_both_sets(hs: Any, tmp_path: Path) -> None:
    selection = hs.select([CODE_DOC, "SPHarness/scripts/a.py"], _code_doc_tree(hs, tmp_path))
    assert (selection.kind, selection.modules) == (hs.MODULES, sorted([*hs.CODE_DOC_TESTS, *GUARDS]))
    assert "code docs" in selection.reason
    assert "changed harness files" in selection.reason


def test_a_script_alone_gives_a_reason_without_the_code_docs(hs: Any, tmp_path: Path) -> None:
    selection = hs.select(["SPHarness/scripts/a.py"], _code_doc_tree(hs, tmp_path))
    assert selection.reason == "the tests of the changed harness files"


@pytest.mark.parametrize("factory", ["CLAUDE.md", "SPHarness/docs/overview.md"])
def test_a_code_doc_and_a_factory_file_read_as_text_select_all(hs: Any, tmp_path: Path, factory: str) -> None:
    selection = hs.select([CODE_DOC, factory], _code_doc_tree(hs, tmp_path))
    assert (selection.kind, selection.modules) == (hs.ALL, [])
    assert factory in selection.reason


def test_an_unknown_change_set_selects_all(hs: Any, tmp_path: Path) -> None:
    selection = hs.select(None, tmp_path)
    assert selection.kind == hs.ALL
    assert selection.reason == "the change set could not be computed"


def test_the_package_init_selects_all(hs: Any, tmp_path: Path) -> None:
    """Every harness run imports the ``SPHarness`` package."""
    selection = hs.select(["SPHarness/__init__.py"], _tree(tmp_path, 8))
    assert selection.kind == hs.ALL
    assert "SPHarness/__init__.py" in selection.reason


def test_below_half_gives_the_modules(hs: Any, tmp_path: Path) -> None:
    """4 of 9 modules → those modules."""
    selection = hs.select(["SPHarness/scripts/a.py"], _tree(tmp_path, 9))
    assert (selection.kind, selection.modules) == (hs.MODULES, GUARDS)
    assert selection.reason


def test_exactly_half_gives_all(hs: Any, tmp_path: Path) -> None:
    """4 of 8 modules → all of SPHarness/tests."""
    selection = hs.select(["SPHarness/scripts/a.py"], _tree(tmp_path, 8))
    assert selection.kind == hs.ALL
    assert selection.reason == "4 of 8 test modules selected: half or more"


def test_guard_modules_count_once(hs: Any, tmp_path: Path) -> None:
    root = _tree(tmp_path, 9)
    _put(root, "SPHarness/tests/test_task_names_project.py", "S = 'a.py'\n")
    assert hs.select(["SPHarness/scripts/a.py"], root).modules == GUARDS


def test_a_missing_guard_module_is_not_selected(hs: Any, tmp_path: Path) -> None:
    root = _tree(tmp_path, 9)
    (root / "SPHarness/tests/test_base_branch_guard.py").unlink()
    assert hs.select(["SPHarness/scripts/a.py"], root).modules == GUARDS[1:]


def test_a_changed_python_file_of_the_harness_selects_the_check_of_the_traces(hs: Any, tmp_path: Path) -> None:
    """It reads the harness's files as text (moved from the gate's extra tests)."""
    root = _tree(tmp_path, 12)
    _put(root, TRACES, "X = 1\n")
    assert TRACES in hs.select(["SPHarness/scripts/a.py"], root).modules
    assert TRACES in hs.select(["SPHarness/tests/test_m0.py"], root).modules


def test_a_changed_test_module_selects_itself_and_the_guards_that_read_the_modules(hs: Any, tmp_path: Path) -> None:
    """The module itself, and the project-check guard, which reads the modules as text."""
    root = _tree(tmp_path, 12)
    _put(root, "SPHarness/tests/test_project_check_guard.py", "X = 1\n")
    assert hs.select(["SPHarness/tests/test_m0.py"], root).modules == [
        "SPHarness/tests/test_m0.py",
        "SPHarness/tests/test_project_check_guard.py",
    ]


def test_a_deleted_test_module_selects_the_guards_only(hs: Any, tmp_path: Path) -> None:
    root = _tree(tmp_path, 12)
    _put(root, "SPHarness/tests/test_project_check_guard.py", "X = 1\n")
    assert hs.select(["SPHarness/tests/test_gone.py"], root).modules == ["SPHarness/tests/test_project_check_guard.py"]


def test_a_changed_helper_selects_its_importers_through_the_helpers(hs: Any, tmp_path: Path) -> None:
    root = _tree(tmp_path, 12)
    _put(root, "SPHarness/tests/_base.py", "X = 1\n")
    _put(root, "SPHarness/tests/_mid.py", "from SPHarness.tests._base import X\n")
    _put(root, "SPHarness/tests/test_direct.py", "from SPHarness.tests import _base\n")
    _put(root, "SPHarness/tests/test_through.py", "from SPHarness.tests._mid import X\n")
    _put(root, "SPHarness/tests/test_other.py", "from SPHarness.tests._helper import X\n")
    assert hs.select(["SPHarness/tests/_base.py"], root).modules == [
        "SPHarness/tests/test_direct.py",
        "SPHarness/tests/test_through.py",
    ]


def test_a_changed_test_module_selects_the_test_modules_that_import_it(hs: Any, tmp_path: Path) -> None:
    """A test module imported by another passes the selection on, as a helper does."""
    root = _tree(tmp_path, 12)
    _put(root, "SPHarness/tests/test_base.py", "X = 1\n")
    _put(root, "SPHarness/tests/test_user.py", "from SPHarness.tests.test_base import X\n")
    _put(root, "SPHarness/tests/_mid.py", "from SPHarness.tests import test_user\n")
    _put(root, "SPHarness/tests/test_far.py", "from SPHarness.tests._mid import test_user\n")
    assert hs.select(["SPHarness/tests/test_base.py"], root).modules == [
        "SPHarness/tests/test_base.py",
        "SPHarness/tests/test_far.py",
        "SPHarness/tests/test_user.py",
    ]


def test_a_script_reaches_the_test_modules_that_import_its_test_module(hs: Any, tmp_path: Path) -> None:
    """A marked module may reach a script only through its unmarked twin."""
    root = _tree(tmp_path, 12)
    _put(root, "SPHarness/scripts/lanes.py", "L = 1\n")
    _put(root, "SPHarness/tests/test_lanes.py", "import lanes\n")
    _put(root, "SPHarness/tests/test_lanes_project.py", "from SPHarness.tests.test_lanes import lanes\n")
    assert hs.select(["SPHarness/scripts/lanes.py"], root).modules == sorted(
        [*GUARDS, "SPHarness/tests/test_lanes.py", "SPHarness/tests/test_lanes_project.py"]
    )


def test_a_deleted_script_still_imported_selects_its_importers(hs: Any, tmp_path: Path) -> None:
    """The import of a module the change set deletes is matched by the change set's path."""
    root = _tree(tmp_path, 12)
    _put(root, "SPHarness/tests/test_stale.py", "def test_x():\n    import gone_script\n")
    _put(root, "SPHarness/scripts/user.py", "from launchers import gone_module\n")
    _put(root, "SPHarness/tests/test_user_script.py", "import user\n")
    assert hs.select(["SPHarness/scripts/gone_script.py"], root).modules == sorted(
        [*GUARDS, "SPHarness/tests/test_stale.py"]
    )
    assert (
        "SPHarness/tests/test_user_script.py" in hs.select(["SPHarness/scripts/launchers/gone_module.py"], root).modules
    )


def test_a_deleted_helper_still_imported_selects_its_importers(hs: Any, tmp_path: Path) -> None:
    root = _tree(tmp_path, 12)
    _put(root, "SPHarness/tests/test_stale.py", "from SPHarness.tests._gone import X\n")
    assert hs.select(["SPHarness/tests/_gone.py"], root).modules == ["SPHarness/tests/test_stale.py"]


def test_a_changed_conftest_selects_the_modules_below_it(hs: Any, tmp_path: Path) -> None:
    root = _tree(tmp_path, 12)
    _put(root, "SPHarness/tests/sub/conftest.py", "X = 1\n")
    _put(root, "SPHarness/tests/sub/test_a.py", "X = 1\n")
    _put(root, "SPHarness/tests/sub/deeper/test_b.py", "X = 1\n")
    assert hs.select(["SPHarness/tests/sub/conftest.py"], root).modules == [
        "SPHarness/tests/sub/deeper/test_b.py",
        "SPHarness/tests/sub/test_a.py",
    ]


def test_a_changed_package_init_under_the_tests_selects_the_modules_below_it(hs: Any, tmp_path: Path) -> None:
    """Python runs a package's ``__init__.py`` before any module below it."""
    root = _tree(tmp_path, 12)
    _put(root, "SPHarness/tests/sub/__init__.py", "")
    _put(root, "SPHarness/tests/sub/test_a.py", "X = 1\n")
    assert hs.select(["SPHarness/tests/sub/__init__.py"], root).modules == ["SPHarness/tests/sub/test_a.py"]


@pytest.mark.parametrize(
    "paths",
    [
        ["tests/test_thing.py", "README.md"],
        [f"{SAMPLE_PRODUCT}/messages.json"],
        [f"{SAMPLE_PRODUCT}/module.py"],
        ["README.md"],
        [f"docs/stories/{SAMPLE_PREFIX}-12.story.md"],
        # A factory Python file outside the harness adds no module.
        ["scripts/build-step.py"],
        ["scripts/gate.py", "tests/test_gate.py"],
        [],
    ],
    ids=lambda paths: paths[0] if paths else "empty",
)
def test_a_change_the_harness_tests_do_not_read_selects_nothing(hs: Any, tmp_path: Path, paths: list[str]) -> None:
    selection = hs.select(paths, _tree(tmp_path, 6))
    assert (selection.kind, selection.modules) == (hs.NONE, [])


def test_a_tree_without_tests_selects_nothing_for_a_script(hs: Any, tmp_path: Path) -> None:
    _put(tmp_path, "SPHarness/scripts/a.py", "X = 1\n")
    assert hs.select(["SPHarness/scripts/a.py"], tmp_path).kind == hs.NONE


def test_the_guard_lists_name_test_modules(hs: Any) -> None:
    for module in (*hs.SCRIPT_GUARD_TESTS, *hs.HARNESS_GUARD_TESTS, *hs.CODE_DOC_TESTS, hs.TRACES_TESTS):
        assert module.startswith("SPHarness/tests/")
        assert Path(module).name.startswith("test_") and module.endswith(".py")


def test_the_caller_guard_is_a_text_guard_of_scripts_and_tests(hs: Any) -> None:
    """``test_verify_project.py`` reads the scripts and the harness tests as text; the module of
    the bricks reads the scripts alone."""
    guard = "SPHarness/tests/test_verify_project.py"
    assert guard in hs.SCRIPT_GUARD_TESTS
    assert guard in hs.HARNESS_GUARD_TESTS
    assert "SPHarness/tests/test_bricks.py" in hs.SCRIPT_GUARD_TESTS


def test_the_check_of_the_citations_is_a_text_guard_of_scripts_and_tests(hs: Any, harness_alone: Path) -> None:
    """``test_no_past_task.py`` reads every file of the harness as text."""
    check = "SPHarness/tests/test_no_past_task.py"
    assert (harness_alone / check).is_file()
    assert check in hs.SCRIPT_GUARD_TESTS
    assert check in hs.HARNESS_GUARD_TESTS


@pytest.mark.real_paths
def test_the_paths_of_the_tree_decide_what_is_factory(hs: Any, tmp_path: Path) -> None:
    """Two trees whose settings differ, one changed file."""
    kinds = {}
    for listed in ("factory", "product"):
        root = tmp_path / listed
        _put(root, "SPHarness/tests/test_m0.py", "X = 1\n")
        write_settings(root, {"paths": {listed: ["ci/"]}})
        kinds[listed] = hs.select(["ci/build.sh"], root).kind
    assert kinds == {"factory": hs.ALL, "product": hs.NONE}


# --------------------------------------------------------------------------- #
# The harness's own tree: the edges the sample trees cannot pin
# --------------------------------------------------------------------------- #


def test_a_child_import_of_sessions_is_selected(hs: Any, harness_alone: Path) -> None:
    selected = hs._closure_tests(["SPHarness/scripts/launchers/sessions.py"], harness_alone)
    assert "SPHarness/tests/test_no_real_sessions.py" in selected


def test_check_doc_drift_selects_the_verify_runners(hs: Any, harness_alone: Path) -> None:
    """The pinned script-to-script edge: verify.py runs the checker."""
    selected = hs._closure_tests(["SPHarness/scripts/check_doc_drift.py"], harness_alone)
    runners = hs._closure_tests(["SPHarness/scripts/verify.py"], harness_alone)
    assert runners
    assert set(runners) <= set(selected)


def test_a_module_imported_in_process_selects_its_tests(hs: Any, harness_alone: Path) -> None:
    """The tests that ``import harness_select`` in their own code, which testmon used to select."""
    selected = hs._closure_tests(["SPHarness/scripts/harness_select.py"], harness_alone)
    assert "SPHarness/tests/test_harness_select.py" in selected


def test_the_guard_lists_name_the_modules_that_scan_the_files(hs: Any, harness_alone: Path) -> None:
    """The modules that read every script, or every test module, as text are where the lists point (the main
    guard ``test_only_a_main_stops`` is in test_task_names.py)."""
    scripts = "".join((harness_alone / path).read_text(encoding="utf-8") for path in hs.SCRIPT_GUARD_TESTS)
    for scan in (
        "def test_no_script_writes_the_prefix",
        "def test_only_a_main_stops",
        "def test_the_tree_names_no_base_branch",
        "def test_the_bricks_place_has_two_homes",
    ):
        assert scan in scripts, scan
    modules = "".join((harness_alone / path).read_text(encoding="utf-8") for path in hs.HARNESS_GUARD_TESTS)
    assert "rglob" in modules
    assert (harness_alone / hs.TRACES_TESTS).is_file()


def test_a_script_change_selects_every_script_guard(hs: Any, harness_alone: Path) -> None:
    selection = hs.select(["SPHarness/scripts/release.py"], harness_alone)
    assert selection.kind == hs.ALL or set(hs.SCRIPT_GUARD_TESTS) <= set(selection.modules)


def test_a_test_module_change_selects_it_and_the_guards(hs: Any, harness_alone: Path) -> None:
    selection = hs.select(["SPHarness/tests/test_targets.py"], harness_alone)
    assert selection.kind == hs.MODULES
    assert {"SPHarness/tests/test_targets.py", *hs.HARNESS_GUARD_TESTS, hs.TRACES_TESTS} == set(selection.modules)


def test_a_test_module_imported_by_others_selects_them(hs: Any, harness_alone: Path) -> None:
    """test_render_agents_project.py reaches ``render_agents`` only through test_render_agents.py."""
    project = "SPHarness/tests/test_render_agents_project.py"
    assert project in hs._closure_tests(["SPHarness/scripts/render_agents.py"], harness_alone)
    assert project in hs._changed_tests(["SPHarness/tests/test_render_agents.py"], harness_alone)

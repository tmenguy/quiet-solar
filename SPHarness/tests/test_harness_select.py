"""``harness_select``: the harness tests a change set calls for, on sample trees (QS-590 AC-2).

Moved from the project's gate, testmon's part replaced by a static import
closure. Each tree is written under ``tmp_path``; the real tree's cases are
in ``test_harness_select_project.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.qs._sample import SAMPLE_PREFIX, SAMPLE_PRODUCT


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
    """A small ``scripts/qs`` and ``tests/qs`` for the closure's rule."""
    scripts = {
        "scripts/qs/check_doc_drift.py": "import names\n",
        "scripts/qs/runner.py": "import subprocess\nsubprocess.run(['python', 'check_doc_drift.py'])\n",
        "scripts/qs/names.py": "X = 1\n",
        "scripts/qs/task_names.py": "Y = 1\n",
        "scripts/qs/finish_task.py": '"""Runs runner.py, says the docstring only."""\nimport task_names\n',
        "scripts/qs/launchers/__init__.py": "",
        "scripts/qs/launchers/sessions.py": "Z = 1\n",
        "scripts/qs/launchers/claude.py": "from launchers import sessions\n",
        "scripts/qs/other/sessions.py": "W = 1\n",
        "scripts/qs/launch.py": "import subprocess\nsubprocess.run(['python', 'launchers/claude.py'])\n",
        "scripts/qs/lonely.py": "V = 1\n",
    }
    tests = {
        "tests/qs/__init__.py": "",
        "tests/qs/test_gate.py": "SCRIPT = 'scripts/qs/runner.py'\n",
        "tests/qs/test_drift.py": "from pathlib import Path\nS = Path('x') / 'check_doc_drift.py'\n",
        "tests/qs/test_names.py": "S = 'task_names.py'\n",
        "tests/qs/test_docstring.py": '"""Runs runner.py."""\n# also check_doc_drift.py in a comment\nX = 1\n',
        "tests/qs/test_launch.py": "S = 'launch.py'\n",
        "tests/qs/test_sessions_dir.py": "from pathlib import Path\nS = Path('s') / 'launchers' / 'sessions.py'\n",
        "tests/qs/test_sessions_bare.py": "S = 'sessions.py'\n",
        "tests/qs/_runner.py": "SCRIPT = 'runner.py'\n",
        "tests/qs/test_via_helper.py": "from tests.qs._runner import SCRIPT\n",
        "tests/qs/sub/__init__.py": "",
        "tests/qs/sub/conftest.py": "SCRIPT = 'names.py'\n",
        "tests/qs/sub/test_under_conftest.py": "X = 1\n",
        "tests/qs/test_gone.py": "S = 'gone.py'\n",
        # Review F-002: a child process that imports the module by name.
        "tests/qs/test_child_import.py": "CODE = 'import sys; from launchers import sessions; print(1)'\n",
        "tests/qs/test_child_top.py": "CODE = 'import sys; import task_names'\n",
        # QS-590: an import in the module's own code, in place of testmon.
        "tests/qs/test_in_process.py": "def test_x():\n    import lonely\n",
        "tests/qs/_imports_claude.py": "from launchers import claude\n",
        "tests/qs/test_via_import_helper.py": "from tests.qs import _imports_claude\n",
    }
    for rel, text in {**scripts, **tests}.items():
        _put(tmp_path, rel, text)
    return tmp_path


class TestClosure:
    """A change to a module selects the tests that run it, import it, or reach it through another script."""

    @staticmethod
    def _sel(hs: Any, root: Path, *changed: str) -> list[str]:
        return [p.removeprefix("tests/qs/") for p in hs._closure_tests(list(changed), root)]

    def test_a_script_run_by_another_script(self, hs: Any, closure_tree: Path) -> None:
        """check_doc_drift.py is run by runner.py: the modules that run either are selected."""
        assert self._sel(hs, closure_tree, "scripts/qs/check_doc_drift.py") == [
            "test_drift.py",
            "test_gate.py",
            "test_via_helper.py",
        ]

    def test_through_an_import(self, hs: Any, closure_tree: Path) -> None:
        """names.py is imported by check_doc_drift.py, which runner.py runs; a conftest that names it covers its
        directory."""
        assert self._sel(hs, closure_tree, "scripts/qs/names.py") == [
            "sub/test_under_conftest.py",
            "test_drift.py",
            "test_gate.py",
            "test_via_helper.py",
        ]

    def test_names_py_does_not_match_task_names_py(self, hs: Any, closure_tree: Path) -> None:
        assert "test_names.py" not in self._sel(hs, closure_tree, "scripts/qs/names.py")
        assert self._sel(hs, closure_tree, "scripts/qs/task_names.py") == ["test_child_top.py", "test_names.py"]

    def test_from_a_package_import_a_module_is_an_edge(self, hs: Any, closure_tree: Path) -> None:
        """``from launchers import sessions`` (launchers/claude.py) is an edge to launchers/sessions.py."""
        assert self._sel(hs, closure_tree, "scripts/qs/launchers/sessions.py") == [
            "test_child_import.py",
            "test_launch.py",
            "test_sessions_dir.py",
            "test_via_import_helper.py",
        ]

    def test_a_child_process_that_imports_the_module_by_name(self, hs: Any, closure_tree: Path) -> None:
        """Review F-002: ``import <module>`` / ``from <package> import <module>`` in a string run as a child."""
        assert "test_child_import.py" in self._sel(hs, closure_tree, "scripts/qs/launchers/sessions.py")
        assert "test_child_top.py" in self._sel(hs, closure_tree, "scripts/qs/task_names.py")
        assert "test_child_top.py" not in self._sel(hs, closure_tree, "scripts/qs/names.py")
        assert "test_child_import.py" not in self._sel(hs, closure_tree, "scripts/qs/other/sessions.py")

    def test_a_package_init_reaches_the_scripts_that_import_its_submodules(self, hs: Any, closure_tree: Path) -> None:
        """Review F-021: ``import a.b`` and ``from a.b import x`` run ``a/__init__.py`` too."""
        _put(closure_tree, "scripts/qs/deep.py", "from launchers.sessions import Z\n")
        _put(closure_tree, "scripts/qs/dotted.py", "import launchers.sessions\n")
        _put(closure_tree, "tests/qs/test_deep.py", "S = 'deep.py'\n")
        _put(closure_tree, "tests/qs/test_dotted.py", "S = 'dotted.py'\n")
        selected = self._sel(hs, closure_tree, "scripts/qs/launchers/__init__.py")
        assert {"test_deep.py", "test_dotted.py"} <= set(selected)

    def test_a_shared_basename_needs_its_directory(self, hs: Any, closure_tree: Path) -> None:
        """``sessions.py`` is not unique: a bare name does not select, the name with its directory does."""
        assert "test_sessions_bare.py" not in self._sel(hs, closure_tree, "scripts/qs/launchers/sessions.py")
        assert "test_sessions_dir.py" not in self._sel(hs, closure_tree, "scripts/qs/other/sessions.py")

    def test_docstrings_and_comments_do_not_count(self, hs: Any, closure_tree: Path) -> None:
        assert "test_docstring.py" not in self._sel(hs, closure_tree, "scripts/qs/check_doc_drift.py")
        # finish_task.py names runner.py in its docstring only: no edge.
        assert self._sel(hs, closure_tree, "scripts/qs/runner.py") == ["test_gate.py", "test_via_helper.py"]

    def test_a_deleted_module_matches_by_its_own_name(self, hs: Any, closure_tree: Path) -> None:
        assert self._sel(hs, closure_tree, "scripts/qs/gone.py") == ["test_gone.py"]

    def test_only_scripts_qs_python_modules_count(self, hs: Any, closure_tree: Path) -> None:
        assert (
            self._sel(hs, closure_tree, "tests/qs/test_gate.py", "docs/x.md", "scripts/qs/agent_templates/a.j2") == []
        )

    def test_a_test_module_that_imports_the_script_in_its_own_code(self, hs: Any, closure_tree: Path) -> None:
        """QS-590 D2: an ``import`` anywhere in the module, run in-process, replaces testmon's selection."""
        assert self._sel(hs, closure_tree, "scripts/qs/lonely.py") == ["test_in_process.py"]

    def test_a_helper_that_imports_a_reached_script_passes_it_on(self, hs: Any, closure_tree: Path) -> None:
        """``_imports_claude.py`` imports launchers/claude.py, which imports sessions.py."""
        assert "test_via_import_helper.py" in self._sel(hs, closure_tree, "scripts/qs/launchers/claude.py")
        assert "test_via_import_helper.py" not in self._sel(hs, closure_tree, "scripts/qs/lonely.py")

    def test_an_import_of_another_package_is_no_edge(self, hs: Any, closure_tree: Path) -> None:
        _put(closure_tree, "tests/qs/test_stdlib.py", "import json\nfrom tests.qs import _runner\nfrom . import x\n")
        assert "test_stdlib.py" not in self._sel(hs, closure_tree, "scripts/qs/lonely.py")

    def test_a_missing_tests_directory_selects_nothing(self, hs: Any, tmp_path: Path) -> None:
        _put(tmp_path, "scripts/qs/a.py", "X = 1\n")
        assert hs._closure_tests(["scripts/qs/a.py"], tmp_path) == []

    def test_an_unparsable_file_is_skipped(self, hs: Any, closure_tree: Path) -> None:
        _put(closure_tree, "scripts/qs/broken.py", "def (:\n")
        _put(closure_tree, "tests/qs/test_broken.py", "def (:\n")
        assert self._sel(hs, closure_tree, "scripts/qs/lonely.py") == ["test_in_process.py"]


# --------------------------------------------------------------------------- #
# The selection
# --------------------------------------------------------------------------- #

GUARDS = [
    "tests/qs/test_base_branch_guard.py",
    "tests/qs/test_task_names.py",
    "tests/qs/test_task_names_project.py",
]
TRACES = "tests/qs/test_project_traces_project.py"


def _tree(root: Path, modules: int) -> Path:
    """``modules`` test modules under tests/qs, the three script guards among them."""
    for i in range(modules - 3):
        _put(root, f"tests/qs/test_m{i}.py", "X = 1\n")
    for guard in GUARDS:
        _put(root, guard, "X = 1\n")
    _put(root, "tests/qs/_helper.py", "X = 1\n")
    _put(root, "scripts/qs/a.py", "X = 1\n")
    return root


@pytest.mark.parametrize(
    "paths",
    [
        ["scripts/worktree-setup.sh"],
        ["scripts/qs/agent_templates/qs-implement-task.md.j2"],
        ["docs/agents/concepts/x.md"],
        [".github/workflows/pr-quality.yml"],
        ["scripts/qs/utils.py", "docs/workflow/overview.md"],
        # Review F-029: the non-Python factory files the old extra-tests table pinned.
        [".claude/commands/implement-task.md"],
        [".claude/settings.json"],
        [".qs/settings.json"],
        [".qs/traces-baseline.json"],
        ["docs/workflow/project-rules.md"],
        ["CLAUDE.md"],
        ["pyproject.toml"],
    ],
    ids=lambda paths: paths[0],
)
def test_a_file_read_as_text_selects_all(hs: Any, tmp_path: Path, paths: list[str]) -> None:
    selection = hs.select(paths, _tree(tmp_path, 8))
    assert (selection.kind, selection.modules) == (hs.ALL, [])
    assert paths[-1] in selection.reason


def test_an_unknown_change_set_selects_all(hs: Any, tmp_path: Path) -> None:
    selection = hs.select(None, tmp_path)
    assert selection.kind == hs.ALL
    assert selection.reason == "the change set could not be computed"


def test_the_package_init_selects_all(hs: Any, tmp_path: Path) -> None:
    """D10: every harness run imports the ``tests`` package, which ``targets`` classifies as product."""
    selection = hs.select(["tests/__init__.py"], _tree(tmp_path, 8))
    assert selection.kind == hs.ALL
    assert "tests/__init__.py" in selection.reason


def test_below_half_gives_the_modules(hs: Any, tmp_path: Path) -> None:
    """3 of 8 modules (one fewer than half) → those modules."""
    selection = hs.select(["scripts/qs/a.py"], _tree(tmp_path, 8))
    assert (selection.kind, selection.modules) == (hs.MODULES, GUARDS)
    assert selection.reason


def test_exactly_half_gives_all(hs: Any, tmp_path: Path) -> None:
    """3 of 6 modules → all of tests/qs."""
    selection = hs.select(["scripts/qs/a.py"], _tree(tmp_path, 6))
    assert selection.kind == hs.ALL
    assert selection.reason == "3 of 6 test modules selected: half or more"


def test_guard_modules_count_once(hs: Any, tmp_path: Path) -> None:
    root = _tree(tmp_path, 8)
    _put(root, "tests/qs/test_task_names_project.py", "S = 'a.py'\n")
    assert hs.select(["scripts/qs/a.py"], root).modules == GUARDS


def test_a_missing_guard_module_is_not_selected(hs: Any, tmp_path: Path) -> None:
    root = _tree(tmp_path, 8)
    (root / "tests/qs/test_base_branch_guard.py").unlink()
    assert hs.select(["scripts/qs/a.py"], root).modules == GUARDS[1:]


def test_a_changed_python_file_of_the_harness_selects_the_ratchet(hs: Any, tmp_path: Path) -> None:
    """The ratchet counts the project's traces in the harness's files as text (moved from the gate's extra tests)."""
    root = _tree(tmp_path, 12)
    _put(root, TRACES, "X = 1\n")
    assert TRACES in hs.select(["scripts/qs/a.py"], root).modules
    assert TRACES in hs.select(["tests/qs/test_m0.py"], root).modules


def test_a_changed_test_module_selects_itself_and_the_guards_that_read_the_modules(hs: Any, tmp_path: Path) -> None:
    """QS-574 AC-9: the project-check guard and the literal guard read the modules as text; QS-590: the module."""
    root = _tree(tmp_path, 12)
    _put(root, "tests/qs/test_project_check_guard.py", "X = 1\n")
    _put(root, "tests/qs/test_literal_guard.py", "X = 1\n")
    assert hs.select(["tests/qs/test_m0.py"], root).modules == [
        "tests/qs/test_literal_guard.py",
        "tests/qs/test_m0.py",
        "tests/qs/test_project_check_guard.py",
    ]


def test_a_deleted_test_module_selects_the_guards_only(hs: Any, tmp_path: Path) -> None:
    root = _tree(tmp_path, 12)
    _put(root, "tests/qs/test_literal_guard.py", "X = 1\n")
    assert hs.select(["tests/qs/test_gone.py"], root).modules == ["tests/qs/test_literal_guard.py"]


def test_a_changed_helper_selects_its_importers_through_the_helpers(hs: Any, tmp_path: Path) -> None:
    root = _tree(tmp_path, 12)
    _put(root, "tests/qs/_base.py", "X = 1\n")
    _put(root, "tests/qs/_mid.py", "from tests.qs._base import X\n")
    _put(root, "tests/qs/test_direct.py", "from tests.qs import _base\n")
    _put(root, "tests/qs/test_through.py", "from tests.qs._mid import X\n")
    _put(root, "tests/qs/test_other.py", "from tests.qs._helper import X\n")
    assert hs.select(["tests/qs/_base.py"], root).modules == ["tests/qs/test_direct.py", "tests/qs/test_through.py"]


def test_a_changed_test_module_selects_the_test_modules_that_import_it(hs: Any, tmp_path: Path) -> None:
    """Review F-001: a test module imported by another passes the selection on, as a helper does."""
    root = _tree(tmp_path, 12)
    _put(root, "tests/qs/test_base.py", "X = 1\n")
    _put(root, "tests/qs/test_user.py", "from tests.qs.test_base import X\n")
    _put(root, "tests/qs/_mid.py", "from tests.qs import test_user\n")
    _put(root, "tests/qs/test_far.py", "from tests.qs._mid import test_user\n")
    assert hs.select(["tests/qs/test_base.py"], root).modules == [
        "tests/qs/test_base.py",
        "tests/qs/test_far.py",
        "tests/qs/test_user.py",
    ]


def test_a_script_reaches_the_test_modules_that_import_its_test_module(hs: Any, tmp_path: Path) -> None:
    """Review F-001: ``test_models_project.py`` reaches ``models`` only through ``test_models.py``."""
    root = _tree(tmp_path, 12)
    _put(root, "scripts/qs/lanes.py", "L = 1\n")
    _put(root, "tests/qs/test_lanes.py", "import lanes\n")
    _put(root, "tests/qs/test_lanes_project.py", "from tests.qs.test_lanes import lanes\n")
    assert hs.select(["scripts/qs/lanes.py"], root).modules == sorted(
        [*GUARDS, "tests/qs/test_lanes.py", "tests/qs/test_lanes_project.py"]
    )


def test_a_deleted_script_still_imported_selects_its_importers(hs: Any, tmp_path: Path) -> None:
    """Review F-009: the import of a module the change set deletes is matched by the change set's path."""
    root = _tree(tmp_path, 12)
    _put(root, "tests/qs/test_stale.py", "def test_x():\n    import gone_script\n")
    _put(root, "scripts/qs/user.py", "from launchers import gone_module\n")
    _put(root, "tests/qs/test_user_script.py", "import user\n")
    assert hs.select(["scripts/qs/gone_script.py"], root).modules == sorted([*GUARDS, "tests/qs/test_stale.py"])
    assert "tests/qs/test_user_script.py" in hs.select(["scripts/qs/launchers/gone_module.py"], root).modules


def test_a_deleted_helper_still_imported_selects_its_importers(hs: Any, tmp_path: Path) -> None:
    root = _tree(tmp_path, 12)
    _put(root, "tests/qs/test_stale.py", "from tests.qs._gone import X\n")
    assert hs.select(["tests/qs/_gone.py"], root).modules == ["tests/qs/test_stale.py"]


def test_a_changed_conftest_selects_the_modules_below_it(hs: Any, tmp_path: Path) -> None:
    root = _tree(tmp_path, 12)
    _put(root, "tests/qs/sub/conftest.py", "X = 1\n")
    _put(root, "tests/qs/sub/test_a.py", "X = 1\n")
    _put(root, "tests/qs/sub/deeper/test_b.py", "X = 1\n")
    assert hs.select(["tests/qs/sub/conftest.py"], root).modules == [
        "tests/qs/sub/deeper/test_b.py",
        "tests/qs/sub/test_a.py",
    ]


def test_a_changed_package_init_under_the_tests_selects_the_modules_below_it(hs: Any, tmp_path: Path) -> None:
    """Python runs a package's ``__init__.py`` before any module below it."""
    root = _tree(tmp_path, 12)
    _put(root, "tests/qs/sub/__init__.py", "")
    _put(root, "tests/qs/sub/test_a.py", "X = 1\n")
    assert hs.select(["tests/qs/sub/__init__.py"], root).modules == ["tests/qs/sub/test_a.py"]


@pytest.mark.parametrize(
    "paths",
    [
        ["tests/test_thing.py", "README.md"],
        [f"{SAMPLE_PRODUCT}/messages.json"],
        [f"{SAMPLE_PRODUCT}/module.py"],
        ["README.md"],
        [f"docs/stories/{SAMPLE_PREFIX}-12.story.md"],
        # D10: a factory Python file outside the harness adds no module.
        ["scripts/release-step.py"],
        ["scripts/gate.py", "tests/test_gate.py"],
        [],
    ],
    ids=lambda paths: paths[0] if paths else "empty",
)
def test_a_change_the_harness_tests_do_not_read_selects_nothing(hs: Any, tmp_path: Path, paths: list[str]) -> None:
    selection = hs.select(paths, _tree(tmp_path, 6))
    assert (selection.kind, selection.modules) == (hs.NONE, [])


def test_a_tree_without_tests_selects_nothing_for_a_script(hs: Any, tmp_path: Path) -> None:
    _put(tmp_path, "scripts/qs/a.py", "X = 1\n")
    assert hs.select(["scripts/qs/a.py"], tmp_path).kind == hs.NONE


def test_the_guard_lists_name_test_modules(hs: Any) -> None:
    for module in (*hs.SCRIPT_GUARD_TESTS, *hs.HARNESS_GUARD_TESTS, hs.TRACES_TESTS):
        assert module.startswith("tests/qs/test_") and module.endswith(".py")


def test_the_caller_guard_is_a_text_guard_of_scripts_and_tests(hs: Any) -> None:
    """QS-580 review F-010: ``test_verify_project.py`` reads the scripts and the harness tests as text."""
    guard = "tests/qs/test_verify_project.py"
    assert guard in hs.SCRIPT_GUARD_TESTS
    assert guard in hs.HARNESS_GUARD_TESTS

"""``harness_select`` on this installation's own tree (QS-590 AC-2): the edges the sample trees cannot pin."""

from __future__ import annotations

from typing import Any

import pytest

from SPHarness.tests._paths import PROJECT_ROOT

pytestmark = pytest.mark.project_check


@pytest.fixture
def hs() -> Any:
    import harness_select  # type: ignore[import-not-found]

    return harness_select


def test_a_child_import_of_sessions_is_selected(hs: Any) -> None:
    selected = hs._closure_tests(["SPHarness/scripts/launchers/sessions.py"], PROJECT_ROOT)
    assert "SPHarness/tests/test_no_real_sessions_project.py" in selected


def test_check_doc_drift_selects_the_verify_runners(hs: Any) -> None:
    """The pinned script-to-script edge: verify.py runs the checker."""
    selected = hs._closure_tests(["SPHarness/scripts/check_doc_drift.py"], PROJECT_ROOT)
    runners = hs._closure_tests(["SPHarness/scripts/verify.py"], PROJECT_ROOT)
    assert runners
    assert set(runners) <= set(selected)


def test_a_module_imported_in_process_selects_its_tests(hs: Any) -> None:
    """D2: the tests that ``import harness_select`` in their own code, which testmon used to select."""
    selected = hs._closure_tests(["SPHarness/scripts/harness_select.py"], PROJECT_ROOT)
    assert "SPHarness/tests/test_harness_select.py" in selected
    assert "SPHarness/tests/test_harness_select_project.py" in selected


def test_the_guard_lists_name_the_modules_that_scan_the_files() -> None:
    """The modules that read every script, or every test module, as text are where the lists point (review F-032:
    the main guard ``test_only_a_main_stops`` is in test_task_names.py)."""
    import harness_select  # type: ignore[import-not-found]

    scripts = "".join((PROJECT_ROOT / path).read_text(encoding="utf-8") for path in harness_select.SCRIPT_GUARD_TESTS)
    for scan in (
        "def test_no_script_writes_the_prefix",
        "def test_only_a_main_stops",
        "def test_the_tree_names_no_base_branch",
        "def test_no_caller_names_the_gate",
    ):
        assert scan in scripts, scan
    modules = "".join((PROJECT_ROOT / path).read_text(encoding="utf-8") for path in harness_select.HARNESS_GUARD_TESTS)
    assert "rglob" in modules
    assert (PROJECT_ROOT / harness_select.TRACES_TESTS).is_file()


def test_a_script_change_selects_every_script_guard(hs: Any) -> None:
    selection = hs.select(["SPHarness/scripts/release.py"], PROJECT_ROOT)
    assert selection.kind == hs.ALL or set(hs.SCRIPT_GUARD_TESTS) <= set(selection.modules)


def test_a_test_module_change_selects_it_and_the_guards(hs: Any) -> None:
    selection = hs.select(["SPHarness/tests/test_targets.py"], PROJECT_ROOT)
    assert selection.kind == hs.MODULES
    assert {"SPHarness/tests/test_targets.py", *hs.HARNESS_GUARD_TESTS, hs.TRACES_TESTS} == set(selection.modules)


def test_a_test_module_imported_by_others_selects_them(hs: Any) -> None:
    """Review F-001: test_models_project.py reaches ``models`` only through test_models.py."""
    selection = hs.select(["SPHarness/scripts/models.py"], PROJECT_ROOT)
    assert selection.kind == hs.ALL or "SPHarness/tests/test_models_project.py" in selection.modules
    selection = hs.select(["SPHarness/tests/test_models.py"], PROJECT_ROOT)
    assert selection.kind == hs.ALL or "SPHarness/tests/test_models_project.py" in selection.modules

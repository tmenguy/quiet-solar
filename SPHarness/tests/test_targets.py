"""Tests for ``SPHarness/scripts/targets.py`` — the lane domain module (QS-332).

One truth table, three consumers (``fetch_issue.py``, ``setup_task.py``,
the quality gate). These tests pin the shared table itself; per-caller
tests only cover wiring (review SG-R1).
"""

from __future__ import annotations

import pytest

from SPHarness.tests._sample import SAMPLE_PRODUCT


@pytest.fixture(name="targets")
def targets_fixture():
    """Import inside the fixture: ``SPHarness/tests/conftest.py``'s autouse
    fixture inserts ``SPHarness/scripts/`` on ``sys.path`` at fixture time and
    purges the module on teardown (same pattern as ``test_context.py``).
    """
    import targets as mod

    return mod


# ---------------------------------------------------------------------------
# classify() — the D5 classification, fully enumerated
# ---------------------------------------------------------------------------

_TOP_LEVEL_SHIPPED = "hacs.json"
# The product paths a release ships (QS-612 D4): rows of test_classify, and the paths is_shipped accepts.
SHIPPED = [
    (f"{SAMPLE_PRODUCT}/module.py", "product"),
    # this installation's package directory, unpatched (QS-573 D3)
    pytest.param("custom_components/quiet_solar/solver.py", "product", marks=pytest.mark.default_prefix_values),
    pytest.param("custom_components/quiet_solar/ui/dashboard.py", "product", marks=pytest.mark.default_prefix_values),
    # known top-level file (review-fix #01)
    (_TOP_LEVEL_SHIPPED, "product"),
]


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        # --- factory prefixes ---
        ("scripts/quality_gate.py", "factory"),
        ("SPHarness/scripts/verify.py", "factory"),
        ("SPHarness/scripts/worktree-setup.sh", "factory"),
        ("SPHarness/tests/test_context.py", "factory"),
        ("SPHarness/tests/agents/test_lane_steps_parity.py", "factory"),
        (".claude/agents/sph-setup-task.md", "factory"),
        (".github/workflows/pr-quality.yml", "factory"),
        ("docs/project/rules.md", "factory"),
        ("docs/project/a-page-of-the-project.md", "factory"),
        ("SPHarness/docs/lanes/bug-product.md", "factory"),
        (".sph/settings.json", "factory"),
        ("SPHarness/pytest.ini", "factory"),
        # --- factory carve-out by the purpose rule (review CR-1) ---
        ("tests/test_quality_gate.py", "factory"),
        # --- factory basenames (top-level only) ---
        ("CLAUDE.md", "factory"),
        (".gitignore", "factory"),
        ("pyproject.toml", "factory"),
        ("setup.cfg", "factory"),
        ("requirements.txt", "factory"),
        ("requirements_test.txt", "factory"),
        # --- product prefixes ---
        *SHIPPED,
        ("tests/test_solver.py", "product"),
        ("tests/ha_tests/test_home.py", "product"),
        ("docs/product/concepts/solver.md", "product"),
        ("docs/product/roadmap.md", "product"),
        # --- known top-level files (review-fix #01: enumerable now,
        # instead of a perpetual unknown-FYI) ---
        ("pytest.ini", "factory"),
        ("setenv.sh", "factory"),
        ("LICENSE", "neutral"),
        # --- enumerated neutral (silent) ---
        ("docs/stories/SMP-332.story.md", "neutral"),
        ("README.md", "neutral"),
        # --- unknown fallthrough (FYI-printed by the gate) ---
        ("some/random/path.txt", "unknown"),
        ("info.md", "unknown"),
        # a nested file matching a factory BASENAME is not top-level
        ("somewhere/pyproject.toml", "unknown"),
        ("somewhere/README.md", "unknown"),
    ],
)
@pytest.mark.usefixtures("sample_product")
def test_classify(targets, path: str, expected: str) -> None:
    assert targets.classify(path) == expected


@pytest.mark.parametrize(("path", "target"), SHIPPED)
@pytest.mark.usefixtures("sample_product")
def test_a_release_ships_the_package_and_its_manifest(targets, path: str, target: str) -> None:
    """QS-612 AC-5: every shipped path is a product path."""
    assert targets.is_shipped(path)
    assert targets.classify(path) == target


@pytest.mark.parametrize(
    "path",
    [
        "tests/test_module.py",
        "docs/product/glossary.md",
        "docs/project/rules.md",
        "SPHarness/scripts/verify.py",
        "CLAUDE.md",
        "README.md",
        f"docs/{_TOP_LEVEL_SHIPPED}",
        f"somewhere/{_TOP_LEVEL_SHIPPED}",
        f"somewhere/{SAMPLE_PRODUCT}/module.py",
    ],
)
@pytest.mark.usefixtures("sample_product")
def test_a_release_ships_nothing_else(targets, path: str) -> None:
    """QS-612 AC-5: the product's tests and docs are product paths that no release ships."""
    assert not targets.is_shipped(path)


def test_the_places_of_the_docs(targets) -> None:
    """QS-617: the project's pages have fixed places; the required and the optional ones."""
    assert (targets.CODE_DOCS_ROOT, targets.PROJECT_DOCS_ROOT) == ("docs/product/", "docs/project/")
    assert targets.REQUIRED_PAGES == (
        "docs/project/context.md",
        "docs/project/rules.md",
        "docs/product/principles.md",
    )
    assert targets.OPTIONAL_PAGES == (
        "docs/product/index.md",
        "docs/product/architecture.md",
        "docs/project/quality-gate.md",
    )


# ---------------------------------------------------------------------------
# parse_axes()
# ---------------------------------------------------------------------------


def test_parse_axes_task_lane(targets) -> None:
    axes = targets.parse_axes(["kind:bug", "target:product"])
    assert axes == {"kind": "bug", "target": "product", "lane": "bug-product"}


@pytest.mark.parametrize("extra", [[], ["scale:task"], ["scale:other"], ["scale:task", "scale:epic"]])
def test_parse_axes_ignores_scale_labels(targets, extra: list[str]) -> None:
    """QS-473 (AC-1): two axes only — a ``scale:*`` label is an unknown
    label like any other, never read."""
    axes = targets.parse_axes(["kind:bug", "target:product", *extra])
    assert axes == {"kind": "bug", "target": "product", "lane": "bug-product"}


def test_parse_axes_unlabelled_is_empty(targets) -> None:
    axes = targets.parse_axes(["bug", "area:solver"])
    assert axes == {"kind": "", "target": "", "lane": ""}


def test_parse_axes_conflicting_axis_is_empty(targets) -> None:
    """Two labels on the same axis → that axis is ambiguous → empty."""
    axes = targets.parse_axes(["target:product", "target:factory", "kind:bug"])
    assert axes["target"] == ""
    assert axes["lane"] == ""


def test_parse_axes_incomplete_has_no_lane(targets) -> None:
    axes = targets.parse_axes(["kind:feature"])
    assert axes["lane"] == ""
    axes = targets.parse_axes(["target:factory"])
    assert axes["lane"] == ""


# ---------------------------------------------------------------------------
# validate_declaration() — THE truth table (D1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "labels",
    [
        ["kind:feature", "target:factory"],
        ["kind:feature", "target:factory", "enhancement"],
        ["kind:bug", "target:product", "scale:task"],
        ["kind:bug", "target:product", "scale:epic", "area:solver"],
    ],
)
def test_validate_declaration_two_axes(targets, labels: list[str]) -> None:
    """QS-473 (AC-2, C3): valid iff exactly one ``kind:*`` and exactly one
    ``target:*``, each holding a known value, whatever else is present."""
    ok, missing, message = targets.validate_declaration(labels)
    assert ok
    assert missing == []
    assert message == ""


@pytest.mark.parametrize(
    ("labels", "expected_missing"),
    [
        (["target:product"], ["kind"]),
        (["kind:bug"], ["target"]),
        (["kind:bug", "kind:feature", "target:product"], ["kind"]),
        (["kind:bug", "target:product", "target:factory"], ["target"]),
        (["kind:chore", "target:product"], ["kind"]),
        (["scale:task"], ["target", "kind"]),
    ],
)
def test_validate_declaration_two_axes_refusals(targets, labels: list[str], expected_missing: list[str]) -> None:
    """A missing, double or unknown-valued axis is refused; ``missing``
    names only ``target`` / ``kind``."""
    ok, missing, message = targets.validate_declaration(labels)
    assert not ok
    assert missing == expected_missing
    first = message.splitlines()[0]
    assert first.startswith("incomplete lane declaration: ")


def test_validate_declaration_empty_labels(targets) -> None:
    ok, missing, message = targets.validate_declaration(["bug"])
    assert not ok
    assert missing == ["target", "kind"]
    # Review-fix #01: every printed command is placeholder-free (apart
    # from <N>, which callers substitute) and runnable verbatim — the
    # user-chosen axes are prose, never `a|b` alternatives baked into
    # the command. With nothing to remove, no command is printed at all.
    assert "run exactly as printed" not in message
    assert "kind:bug|kind:feature" not in message
    assert "target:product|target:factory" not in message
    assert "kind:bug / kind:feature" in message
    assert "target:product / target:factory" in message
    assert "user's chosen value" in message


def test_validate_declaration_partial_reports_only_missing_axes(targets) -> None:
    ok, missing, message = targets.validate_declaration(["kind:bug"])
    assert not ok
    assert missing == ["target"]
    # Nothing to remove → NO verbatim command is printed (running one
    # would create junk labels); the choice is prose.
    assert "run exactly as printed" not in message
    assert 'gh issue edit <N> --add-label "' not in message
    assert 'gh issue edit <N> --remove-label "' not in message
    assert "target:product / target:factory" in message
    assert "kind:bug" not in message


def test_validate_declaration_two_targets_is_invalid(targets) -> None:
    ok, missing, message = targets.validate_declaration(["kind:bug", "target:product", "target:factory"])
    assert not ok
    assert "target" in missing
    # Executable remedy: remove BOTH, then re-add the chosen one.
    assert 'gh issue edit <N> --remove-label "target:factory,target:product"' in message
    assert "target:product / target:factory" in message


def test_validate_declaration_two_kinds_is_invalid(targets) -> None:
    ok, missing, message = targets.validate_declaration(["kind:bug", "kind:feature", "target:product"])
    assert not ok
    assert "kind" in missing
    assert 'gh issue edit <N> --remove-label "kind:bug,kind:feature"' in message


@pytest.mark.parametrize(
    ("labels", "stray", "choices"),
    [
        (
            ["kind:chore", "target:product"],
            "kind:chore",
            "kind:bug / kind:feature",
        ),
        (
            ["kind:bug", "target:banana"],
            "target:banana",
            "target:product / target:factory",
        ),
    ],
)
def test_validate_declaration_non_canonical_value_remediation_converges(
    targets, labels: list[str], stray: str, choices: str
) -> None:
    """Review-fix #02 (should-fix): a single non-canonical axis value
    (`kind:chore`, `target:banana`) fired the missing-axis branch but
    never removed the stray label — obeying the printed remediation
    produced a duplicate-axis failure on the next run (a guaranteed
    second round-trip). The remediation must remove the unrecognized
    label AND prompt the canonical addition, in one executable set."""
    ok, missing, message = targets.validate_declaration(labels)
    assert not ok
    assert f'gh issue edit <N> --remove-label "{stray}"' in message
    assert choices in message
    # Still executable verbatim: no pipe alternatives anywhere.
    assert "|" not in message


# ---------------------------------------------------------------------------
# __main__ classification query (AC-10 / review DP2-08)
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("sample_product")
def test_main_classifies_paths(targets, capsys: pytest.CaptureFixture[str]) -> None:
    targets.main(["SPHarness/scripts/targets.py", f"{SAMPLE_PRODUCT}/x.py", "mystery.bin"])
    out = capsys.readouterr().out.splitlines()
    assert out == [
        "factory\tSPHarness/scripts/targets.py",
        f"product\t{SAMPLE_PRODUCT}/x.py",
        "unknown\tmystery.bin",
    ]


def test_main_no_args_errors(targets) -> None:
    with pytest.raises(SystemExit):
        targets.main([])

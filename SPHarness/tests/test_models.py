"""Tests for ``SPHarness/scripts/models.py`` — the per-phase model policy."""

from __future__ import annotations

import sys

import pytest

from SPHarness.tests._paths import AGENT_TEMPLATES, HARNESS_DOCS, HARNESS_SCRIPTS

TEMPLATES_DIR = AGENT_TEMPLATES

# Module-scope import needs ``SPHarness/scripts`` on ``sys.path`` before the
# per-test conftest fixture fires (same idiom as ``test_render_agents.py``).
sys.path.insert(0, str(HARNESS_SCRIPTS))

import models  # type: ignore[import-not-found]  # noqa: E402
import render_agents  # type: ignore[import-not-found]  # noqa: E402
import targets  # type: ignore[import-not-found]  # noqa: E402
from launchers.phases import PHASE_TO_AGENT  # type: ignore[import-not-found]  # noqa: E402

_ODD_LANES = (None, "", "not-a-lane", "feature-nope")
_EFFORT_LEVELS = {"low", "medium", "high", "xhigh", "max"}
_CLAUDE_ALIASES = {"opus", "fable", "sonnet", "haiku"}

_FLAT_TABLE = [
    ("sph-plan-concrete-planner", "deep"),
    ("sph-plan-dev-proxy", "deep"),
    ("sph-plan-scope-guardian", "frontier"),
    ("sph-plan-delta-auditor", "light"),
    ("sph-plan-slice-auditor", "deep"),
    ("sph-diag-root-cause-skeptic", "deep"),
    ("sph-diag-fix-minimalist", "frontier"),
    ("sph-implement-task", "deep"),
    ("sph-implement-setup-task", "deep"),
    ("sph-review-edge-case-hunter", "deep"),
    ("sph-review-correctness-hunter", "deep"),
    ("sph-review-fit-auditor", "frontier"),
    ("sph-review-acceptance-auditor", "frontier"),
    ("sph-review-regression-proof", "frontier"),
    ("sph-review-finding-verifier", "deep"),
    ("sph-finish-task", "fast"),
    ("sph-setup-task", "light"),
    ("sph-release", "fast"),
]

# --- resolve() -------------------------------------------------------------


@pytest.mark.parametrize("lane", (*models.LANES, *_ODD_LANES))
def test_every_stem_resolves_to_a_class(lane: str | None) -> None:
    for stem in models.STEMS:
        assert models.resolve(lane, stem) in models.CLASSES


def test_classes_exact() -> None:
    assert {"deep", "frontier", "light", "fast"} == models.CLASSES


def test_stems_match_registry_and_templates() -> None:
    assert models.STEMS == render_agents.ORCHESTRATORS | render_agents.SUBAGENTS
    assert set(render_agents._discover_stems(TEMPLATES_DIR)) == models.STEMS


def test_phase_agents_have_policy_rows() -> None:
    assert set(PHASE_TO_AGENT.values()) <= models.STEMS


@pytest.mark.parametrize("stem", ["sph-create-plan", "sph-diagnose-task"])
def test_planning_kind_gate(stem: str) -> None:
    for lane in ("bug-product", "bug-factory"):
        assert models.resolve(lane, stem) == "deep"
    for lane in ("feature-product", "feature-factory"):
        assert models.resolve(lane, stem) == "frontier"
    for lane in _ODD_LANES:
        assert models.resolve(lane, stem) == "deep"


def test_flat_rows_are_lane_invariant() -> None:
    for stem, _cls in _FLAT_TABLE:
        seen = {models.resolve(lane, stem) for lane in (*models.LANES, None)}
        assert len(seen) == 1, stem


@pytest.mark.parametrize(("stem", "cls"), _FLAT_TABLE)
def test_flat_table_literal(stem: str, cls: str) -> None:
    assert models.resolve("feature-factory", stem) == cls
    assert models.resolve(None, stem) == cls


def test_flat_table_covers_every_non_planning_stem() -> None:
    assert {s for s, _ in _FLAT_TABLE} == models.STEMS - {"sph-create-plan", "sph-diagnose-task"}


def test_unknown_stem_raises() -> None:
    with pytest.raises(models.ModelPolicyError, match="sph-nope"):
        models.resolve(None, "sph-nope")
    assert issubclass(models.ModelPolicyError, ValueError)


def test_lanes_derivation_and_lane_files() -> None:
    """The lanes are derived from the kinds and targets."""
    expected = tuple(f"{k}-{t}" for k in targets.KINDS for t in targets.TARGETS)
    assert expected == models.LANES


def test_only_the_diverging_lane_has_its_own_file() -> None:
    lane_files = {p.stem for p in (HARNESS_DOCS / "lanes").glob("*.md")}
    assert lane_files == {"bug-product"}
    assert lane_files <= set(models.LANES)


# --- class → model ---------------------------------------------------------


def test_every_class_has_a_model() -> None:
    assert set(models.MODELS) == models.CLASSES


def test_frontier_names_a_model() -> None:
    """The frontier class holds a model id, any one: it may be the deep model too (QS-518, the user's choice)."""
    assert isinstance(models.MODELS["frontier"], str) and models.MODELS["frontier"].strip()
    assert models.CLAUDE_CLI_FLOOR == (2, 1, 280)


def test_models_have_no_bare_alias() -> None:
    for value in models.MODELS.values():
        assert value not in _CLAUDE_ALIASES


def test_model_for_rejects_an_unknown_class() -> None:
    with pytest.raises(KeyError):
        models.model_for("nope")


# --- class_of ----------------------------------------------------------------


def test_class_of() -> None:
    for cls in models.CLASSES:
        assert models.class_of(cls) == cls
    for value in ("opus", "claude-opus-4-8", "inherit"):
        assert models.class_of(value) is None


# --- effort -------------------------------------------------------------


def test_class_effort_complete_and_valid() -> None:
    assert set(models.CLASS_EFFORT) == models.CLASSES
    for value in models.CLASS_EFFORT.values():
        assert value is None or value in _EFFORT_LEVELS


def test_class_effort_literals() -> None:
    assert models.CLASS_EFFORT == {
        "deep": "high",
        "frontier": "high",
        "light": "medium",
        "fast": None,
    }
    assert models.effort_for("fast") is None
    assert models.effort_for("light") == "medium"
    with pytest.raises(KeyError):
        models.effort_for("nope")


def test_planning_classes_share_effort() -> None:
    # The day these diverge, the ``lane`` passed to the launcher's pin
    # writer becomes load-bearing.
    assert models.CLASS_EFFORT["deep"] == models.CLASS_EFFORT["frontier"]

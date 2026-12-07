"""QS-332 (B3): the 4 lane issue forms, one per lane, exact labels.

QS-473: a lane is declared by one ``kind:*`` and one ``target:*`` label —
no ``scale:*`` label, no "Parent epic" field.

GitHub issue forms attach FIXED labels per template — a dropdown cannot
change labels — so exact lane labels by construction require one form
per lane (story D3, path 1).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_DIR = REPO_ROOT / ".github" / "ISSUE_TEMPLATE"

# The D3 table: form basename → exact fixed label set.
#
# Review-fix #03 (user decision) amends D3: the legacy `bug` /
# `enhancement` labels are NO LONGER attached. They created a label-set
# asymmetry between the two birth paths — the web forms emitted them
# while the agent path (`--labels "kind:bug,target:product"`)
# did not, so the same lane produced two different label sets and skewed
# any filter keyed on the plain labels. Both paths now produce the
# axis-only set. Their only code consumer (`story_type`) was deleted by
# this same task.
EXPECTED_LABELS = {
    "bug-product": ["kind:bug", "target:product"],
    "feature-product": ["kind:feature", "target:product"],
    "bug-factory": ["kind:bug", "target:factory", "area:dev-pipeline"],
    "feature-factory": ["kind:feature", "target:factory", "area:dev-pipeline"],
}

# Review-fix #03: pinned as GONE from every form, not merely absent from
# the table above — a future edit re-adding one must fail loudly.
LEGACY_LABELS = ("bug", "enhancement")



def _load(form: str) -> dict:
    return yaml.safe_load((TEMPLATE_DIR / f"{form}.yml").read_text(encoding="utf-8"))


def _field_labels(form: str) -> list[str]:
    return [
        item["attributes"].get("label", "")
        for item in _load(form)["body"]
    ]


def test_exactly_the_four_lane_forms_plus_config_exist() -> None:
    names = sorted(p.name for p in TEMPLATE_DIR.iterdir() if p.suffix == ".yml")
    assert names == sorted([*(f"{f}.yml" for f in EXPECTED_LABELS), "config.yml"])


def test_legacy_templates_are_gone() -> None:
    assert not (TEMPLATE_DIR / "bug_report.yml").exists()
    assert not (TEMPLATE_DIR / "feature_request.yml").exists()


@pytest.mark.parametrize("form", sorted(EXPECTED_LABELS))
def test_form_carries_exactly_its_lane_labels(form: str) -> None:
    assert _load(form)["labels"] == EXPECTED_LABELS[form]


@pytest.mark.parametrize("form", sorted(EXPECTED_LABELS))
def test_no_form_attaches_a_legacy_label(form: str) -> None:
    """Review-fix #03: both birth paths must produce the SAME label set
    for a lane — the web forms no longer attach `bug`/`enhancement`."""
    attached = _load(form)["labels"]
    assert not set(LEGACY_LABELS) & set(attached), (
        f"{form}.yml still attaches a legacy label: "
        f"{sorted(set(LEGACY_LABELS) & set(attached))}. The agent birth "
        f"path emits axis labels only; the two paths must not disagree."
    )


@pytest.mark.parametrize("form", sorted(EXPECTED_LABELS))
def test_form_declares_one_kind_one_target_and_no_scale(form: str) -> None:
    """QS-473 (AC-13): one ``kind:*``, one ``target:*``, no ``scale:*``."""
    labels = _load(form)["labels"]
    assert len([lb for lb in labels if lb.startswith("kind:")]) == 1
    assert len([lb for lb in labels if lb.startswith("target:")]) == 1
    assert not [lb for lb in labels if lb.startswith("scale:")]


@pytest.mark.parametrize("form", sorted(EXPECTED_LABELS))
def test_no_form_has_a_parent_epic_field(form: str) -> None:
    """QS-473 (AC-13): nothing reads a parent-epic declaration any more."""
    assert "Parent epic" not in _field_labels(form)
    assert "parent_epic" not in [item.get("id") for item in _load(form)["body"]]


def test_blank_issues_are_disabled() -> None:
    config = yaml.safe_load((TEMPLATE_DIR / "config.yml").read_text(encoding="utf-8"))
    assert config["blank_issues_enabled"] is False

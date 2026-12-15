"""The 4 lane issue forms, one per lane, exact labels.

A lane is declared by one ``kind:*`` and one ``target:*`` label.

GitHub issue forms attach FIXED labels per template — a dropdown cannot
change labels — so exact lane labels by construction require one form
per lane (story D3, path 1).
"""

from __future__ import annotations

import pytest
import yaml

from SPHarness.tests._paths import PROJECT_ROOT

pytestmark = pytest.mark.project_check

TEMPLATE_DIR = PROJECT_ROOT / ".github" / "ISSUE_TEMPLATE"

# Form basename → exact fixed label set. The agent birth path
# (`--labels "kind:bug,target:product"`) emits the same axis labels, so
# both paths give a lane one label set.
EXPECTED_LABELS = {
    "bug-product": ["kind:bug", "target:product"],
    "feature-product": ["kind:feature", "target:product"],
    "bug-factory": ["kind:bug", "target:factory", "area:dev-pipeline"],
    "feature-factory": ["kind:feature", "target:factory", "area:dev-pipeline"],
}


def _load(form: str) -> dict:
    return yaml.safe_load((TEMPLATE_DIR / f"{form}.yml").read_text(encoding="utf-8"))


def test_exactly_the_four_lane_forms_plus_config_exist() -> None:
    names = sorted(p.name for p in TEMPLATE_DIR.iterdir() if p.suffix == ".yml")
    assert names == sorted([*(f"{f}.yml" for f in EXPECTED_LABELS), "config.yml"])


@pytest.mark.parametrize("form", sorted(EXPECTED_LABELS))
def test_form_carries_exactly_its_lane_labels(form: str) -> None:
    assert _load(form)["labels"] == EXPECTED_LABELS[form]


def test_blank_issues_are_disabled() -> None:
    config = yaml.safe_load((TEMPLATE_DIR / "config.yml").read_text(encoding="utf-8"))
    assert config["blank_issues_enabled"] is False

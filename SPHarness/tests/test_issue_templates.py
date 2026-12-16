"""The project's issue forms: one per lane, each with the labels that declare it.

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


def test_each_lane_has_its_one_form() -> None:
    """Each form has one ``kind:`` and one ``target:``, those of a lane; no two forms share a lane, none is missing.
    The other labels of a form are the project's choice."""
    import models  # type: ignore[import-not-found]

    declared = {}
    for path in sorted(TEMPLATE_DIR.glob("*.yml")):
        if path.name == "config.yml":
            continue
        labels = yaml.safe_load(path.read_text(encoding="utf-8"))["labels"]
        declared[path.name] = [label for label in labels if label.startswith(("kind:", "target:"))]
    expected = [["kind:" + kind, "target:" + target] for kind, target in (lane.split("-") for lane in models.LANES)]
    assert sorted(sorted(axes) for axes in declared.values()) == sorted(expected), declared


def test_blank_issues_are_disabled() -> None:
    config = yaml.safe_load((TEMPLATE_DIR / "config.yml").read_text(encoding="utf-8"))
    assert config["blank_issues_enabled"] is False

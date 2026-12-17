"""The issue forms the harness gives a project: one per lane, each with the labels that declare it.

A lane is declared by one ``kind:*`` and one ``target:*`` label. GitHub issue
forms attach FIXED labels per template — a dropdown cannot change labels — so
exact lane labels by construction require one form per lane.
``check_project.py`` holds the forms of a project to the same rule, but that
two of them may share a lane.
"""

from __future__ import annotations

import yaml

from SPHarness.tests._paths import HARNESS_INSTALL

FORMS = HARNESS_INSTALL / "issue-forms"


def test_each_lane_has_its_one_form() -> None:
    """Named after its lane, with the two labels of the lane and no other: a project adds its own."""
    import models  # type: ignore[import-not-found]

    declared = {
        path.stem: yaml.safe_load(path.read_text(encoding="utf-8"))["labels"]
        for path in FORMS.glob("*.yml")
        if path.name != "config.yml"
    }
    assert declared == {lane: [f"kind:{lane.split('-')[0]}", f"target:{lane.split('-')[1]}"] for lane in models.LANES}


def test_a_bug_form_asks_for_the_logs() -> None:
    for path in FORMS.glob("*-*.yml"):
        fields = [field["id"] for field in yaml.safe_load(path.read_text(encoding="utf-8"))["body"]]
        assert fields == ["description", *(["logs"] if path.name.startswith("bug-") else [])], path.name


def test_blank_issues_are_disabled() -> None:
    config = yaml.safe_load((FORMS / "config.yml").read_text(encoding="utf-8"))
    assert config["blank_issues_enabled"] is False

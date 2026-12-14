"""This installation's review doc states the finding rule once, and the replaced rules are gone (QS-560).

Split from ``test_finding_rule.py``: these tests read ``docs/workflow/``.
"""

from __future__ import annotations

import pytest

from tests.qs._paths import PROJECT_ROOT
from tests.qs.agents._rendered import collapsed

pytestmark = pytest.mark.project_check

WORKFLOW = PROJECT_ROOT / "docs" / "workflow"


def test_the_review_doc_states_the_rules_once() -> None:
    """AC-8: the review doc states the finding rule once; the replaced sentences are gone."""
    review = collapsed((WORKFLOW / "adversarial-review.md").read_text(encoding="utf-8"))
    assert review.count("A finding states its consequence: what behaviour breaks, and for whom.") == 1
    assert "a `nice-to-have` that carries a question is still asked" not in review
    assert "a story changed since its last review" not in review
    protocols = collapsed((WORKFLOW / "phase-protocols.md").read_text(encoding="utf-8"))
    assert "if the plan changed since the last review" not in protocols

"""Every relative Markdown link of this installation's docs resolves.

Split from ``test_doc_links_resolve.py`` (QS-547 D6): it reads
``CLAUDE.md``, ``docs/workflow/**`` and ``docs/agents/**``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.qs._paths import PROJECT_ROOT
from tests.qs.docs.test_agent_dir_links import _scanned_files
from tests.qs.docs.test_doc_links_resolve import _broken

pytestmark = pytest.mark.project_check


@pytest.mark.parametrize("path", _scanned_files(), ids=lambda p: str(p.relative_to(PROJECT_ROOT)))
def test_every_relative_link_resolves(path: Path) -> None:
    broken = _broken(path, PROJECT_ROOT)
    assert not broken, f"{path.relative_to(PROJECT_ROOT)} has links that do not resolve: {broken}"

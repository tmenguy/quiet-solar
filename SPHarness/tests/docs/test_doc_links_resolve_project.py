"""Every relative Markdown link of the project's pages, and of the harness's, resolves.

It reads ``AGENTS.md``, ``CLAUDE.md``, ``SPHarness/docs/**``, ``docs/product/**`` and ``docs/project/**``.
"""

from __future__ import annotations

import pytest

from SPHarness.tests._paths import PROJECT_ROOT
from SPHarness.tests.docs.test_agent_dir_links import _scanned_files
from SPHarness.tests.docs.test_doc_links_resolve import _broken

pytestmark = pytest.mark.project_check


def test_every_relative_link_resolves() -> None:
    broken = {
        str(path.relative_to(PROJECT_ROOT)): found
        for path in _scanned_files()
        if (found := _broken(path, PROJECT_ROOT))
    }
    assert broken == {}

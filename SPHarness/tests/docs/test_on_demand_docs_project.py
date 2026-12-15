"""The paths and flags an on-demand doc of this installation names exist.

Split from ``test_on_demand_docs.py`` (QS-547 D6): it reads this
installation's ``docs/``.
"""

from __future__ import annotations

import pytest

from SPHarness.tests._paths import HARNESS_SCRIPTS, PROJECT_ROOT
from SPHarness.tests.agents.test_prompts_match_code import _CALL_RE, _FLAG_RE, _PATH_RE
from SPHarness.tests.docs.test_on_demand_docs import SIDE_FILES

pytestmark = pytest.mark.project_check


@pytest.mark.parametrize("doc", SIDE_FILES)
def test_paths_and_flags_named_in_the_side_file_exist(doc: str) -> None:
    text = (PROJECT_ROOT / doc).read_text(encoding="utf-8")
    paths = _PATH_RE.findall(text)
    assert [path for path in paths if path.startswith("SPHarness/")], "no path found: the scan is broken"
    assert not [path for path in paths if not (PROJECT_ROOT / path).exists()]
    unknown = set()
    checked = 0
    for script, rest in _CALL_RE.findall(text):
        source = (HARNESS_SCRIPTS / f"{script}.py").read_text(encoding="utf-8")
        for flag in _FLAG_RE.findall(rest):
            checked += 1
            if f'"{flag}"' not in source:
                unknown.add(f"{script}.py {flag}")
    assert checked, "no script call found: the scan is broken"
    assert not unknown, "\n".join(sorted(unknown))

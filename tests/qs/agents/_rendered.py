"""Session-cached rendering of the agent files for the agent tests.

The agent files under ``.claude/agents/`` are gitignored, rendered
outputs: on a fresh clone with no render they do not exist, so the tests
must not read the working-tree copies. This helper renders the tracked
templates once into a temp dir, with no task bound, and exposes the agents
dir.
"""

from __future__ import annotations

import atexit
import re
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_TEMPLATES = REPO_ROOT / "scripts" / "qs" / "agent_templates"

# ``render_agents`` is a top-level module under ``scripts/qs/`` — put it on
# ``sys.path`` here (idempotent with the autouse fixture) so this module can
# import it at import time, before the fixture fires.
sys.path.insert(0, str(REPO_ROOT / "scripts" / "qs"))

import issue_links  # type: ignore[import-not-found]  # noqa: E402
import render_agents as _r  # type: ignore[import-not-found]  # noqa: E402

_cache: list[Path] = []


def rendered_root() -> Path:
    """Render all templates once into a cached temp dir."""
    if not _cache:
        tmp = Path(tempfile.mkdtemp(prefix="qs_rendered_"))
        atexit.register(shutil.rmtree, tmp, ignore_errors=True)
        ctx = _r.build_render_context(tmp, bound=False, fetch=False)
        _r.render_all(tmp, context=ctx, out_root=tmp, templates_dir=_TEMPLATES)
        _cache.append(tmp)
    return _cache[0]


def agents_dir() -> Path:
    """Return the rendered ``.claude/agents`` dir."""
    return rendered_root() / ".claude" / "agents"


def section(text: str, start: str, end: str) -> str:
    """The text from the line that starts with ``start`` up to the next line that starts with ``end``."""
    match = re.search(rf"^[ \t]*{re.escape(start)}.*?(?=^[ \t]*{re.escape(end)})", text, re.DOTALL | re.MULTILINE)
    assert match, f"section {start!r} … {end!r} not found"
    return match.group(0)


def without_fences(text: str) -> str:
    """The text with each fenced block's lines blanked, as ``issue_links.fenced_lines`` reads them; the line count is kept."""
    lines = text.split("\n")
    return "\n".join(
        "" if fenced else line for line, fenced in zip(lines, issue_links.fenced_lines(lines), strict=True)
    )


def collapsed(text: str) -> str:
    """The text on single spaces: the prompts wrap their lines."""
    return re.sub(r"\s+", " ", text)

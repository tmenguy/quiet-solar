"""Session-cached rendering of the agent files for the agent tests.

The harness agent files under ``.claude/agents/`` and ``.opencode/agents/``
are gitignored, rendered outputs: on a fresh clone with no render they do
not exist, so the tests must not read the working-tree copies. This helper
renders the tracked templates once into a temp dir, with no task bound, and
exposes the per-harness agents dir.
"""

from __future__ import annotations

import atexit
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_TEMPLATES = REPO_ROOT / "scripts" / "qs" / "agent_templates"
_LANES = REPO_ROOT / "docs" / "workflow" / "lanes"

# ``render_agents`` is a top-level module under ``scripts/qs/`` — put it on
# ``sys.path`` here (idempotent with the autouse fixture) so this module can
# import it at import time, before the fixture fires.
sys.path.insert(0, str(REPO_ROOT / "scripts" / "qs"))

import render_agents as _r  # type: ignore[import-not-found]  # noqa: E402

_cache: list[Path] = []


def rendered_root() -> Path:
    """Render all templates once into a cached temp dir."""
    if not _cache:
        tmp = Path(tempfile.mkdtemp(prefix="qs_rendered_"))
        atexit.register(shutil.rmtree, tmp, ignore_errors=True)
        ctx = _r.build_render_context(tmp, bound=False, fetch=False, lanes_dir=_LANES)
        _r.render_all(tmp, context=ctx, out_root=tmp, templates_dir=_TEMPLATES)
        _cache.append(tmp)
    return _cache[0]


def agents_dir(harness: str = "claude") -> Path:
    """Return the rendered ``<harness>/agents`` dir."""
    sub = ".claude" if harness in ("claude", "claude-code") else ".opencode"
    return rendered_root() / sub / "agents"

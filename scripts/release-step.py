#!/usr/bin/env python3
"""Quiet Solar's release step (QS-579): bump the integration's version.

Usage::

    scripts/release-step.py <version>

``SPHarness/scripts/release.py`` runs it, named by the setting ``release_step``
of ``.sph/settings.json``, from the main checkout, with the version of the
release (``YYYY.MM.DD.N``, the tag without its ``v``). It sets the
``version`` of ``custom_components/quiet_solar/manifest.json``, relative to
the current directory, and changes nothing else in the file; the release
commits what it changed. Exit 0 when done, 1 when the manifest cannot be
read or written, 2 on bad arguments.

Standard library only.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

MANIFEST = Path("custom_components") / "quiet_solar" / "manifest.json"


def main(argv: list[str]) -> int:
    if len(argv) != 1 or not argv[0]:
        print("Usage: release-step.py <version>", file=sys.stderr)
        return 2
    version = argv[0]
    try:
        content = MANIFEST.read_text(encoding="utf-8")
        MANIFEST.write_text(re.sub(r'"version":\s*"[^"]*"', f'"version": "{version}"', content), encoding="utf-8")
    except OSError as exc:
        print(f"release-step.py: cannot bump {MANIFEST}: {exc}", file=sys.stderr)
        return 1
    print(f"Bumped {MANIFEST} to {version}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

#!/bin/bash
# Quiet Solar's version, for the harness's release
# (SPHarness/docs/project-scripts.md): the integration's manifest.
#
#   bash scripts/project/release.sh <version>

set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 2

python=venv/bin/python
[ -x "$python" ] || python=python
exec "$python" scripts/release-step.py "$@"

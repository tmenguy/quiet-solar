#!/bin/bash
# Quiet Solar's version, for the harness's release
# (SPHarness/docs/project-scripts.md): the integration's manifest.
#
#   bash scripts/project/release.sh <version>

set -u
. "$(dirname "${BASH_SOURCE[0]}")/../brick-python.sh"
exec "$python" scripts/release-step.py "$@"

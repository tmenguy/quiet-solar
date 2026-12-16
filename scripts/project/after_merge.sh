#!/bin/bash
# What Quiet Solar's main checkout does after a merge, for the harness
# (SPHarness/docs/project-scripts.md): the testmon baseline of its new head.
#
#   bash scripts/project/after_merge.sh <worktree>
#
# The finish reports its one line of output.

set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 2

python=venv/bin/python
[ -x "$python" ] || python=python
exec "$python" scripts/quality_gate.py --after-merge "$@"

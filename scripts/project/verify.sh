#!/bin/bash
# Quiet Solar's checks and tests, for the harness (SPHarness/docs/project-scripts.md):
#
#   bash scripts/project/verify.sh check            lint, format, types, translations: no test
#   bash scripts/project/verify.sh test <paths>     the named test files, directories or node ids
#   bash scripts/project/verify.sh test-impacted    the tests the change set can affect, the changed lines covered
#   bash scripts/project/verify.sh test-all         the whole suite, at 100 % coverage
#
# Each is a mode of scripts/quality_gate.py, which reads SPH_BASE and
# SPH_CHANGED_FILES. Exit code: 0 passed, 1 failed, 2 could not run.

set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 2

case "${1:-}" in
    check)         mode=--check ;;
    test)          mode=--quick ;;
    test-impacted) mode=--impacted ;;
    test-all)      mode=--test-all ;;
    *)
        echo "Usage: bash scripts/project/verify.sh check | test <paths> | test-impacted | test-all" >&2
        exit 2
        ;;
esac
shift

python=venv/bin/python
[ -x "$python" ] || python=python
if ! command -v "$python" >/dev/null; then
    echo "verify.sh: no Python: neither venv/bin/python nor python on PATH (bash setenv.sh builds venv)" >&2
    exit 2
fi
exec "$python" scripts/quality_gate.py "$mode" "$@"

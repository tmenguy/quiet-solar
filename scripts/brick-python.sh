# Sourced by the bricks of scripts/project/ that start a Python script: goes to
# the root of the checkout, and sets `python` to the project's interpreter,
# venv/bin/python when it exists, else the `python` of PATH. With neither, the
# brick could not run: exit 2.

cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 2

python=venv/bin/python
[ -x "$python" ] || python=python
if ! command -v "$python" >/dev/null; then
    echo "$(basename "$0"): no Python: neither venv/bin/python nor python on PATH (bash setenv.sh builds venv)" >&2
    exit 2
fi

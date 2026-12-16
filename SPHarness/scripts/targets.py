#!/usr/bin/env python3
"""Lane domain module: axes, declaration validity, path targets.

Single machine-readable source of truth for the lane model — 4 lanes =
{bug, feature} x {product, factory}, declared by exactly one ``kind:*``
and exactly one ``target:*`` label. The reasons of the model are in
``SPHarness/docs/lane-model.md``. Three consumers in-repo: the quality
gate, ``fetch_issue.py`` and ``setup_task.py`` (declaration validation).
The declaration-validity rule lives HERE and only here (one truth table).

``classify`` is the repository's one path classifier: the gate uses it
for the lane check and to tell which changed files are harness files.
Standard library only: the gate imports this module on a bare CI
interpreter.

Ad-hoc classification query::

    python SPHarness/scripts/targets.py <path> [<path> ...]
"""

from __future__ import annotations

import sys

KINDS = ("bug", "feature")
TARGETS = ("product", "factory")

# --- classify(): fully enumerated classification (story D5) ---------------

# Factory carve-outs by the PURPOSE rule: these pin factory code even
# though their path prefix says otherwise (review CR-1).
_FACTORY_CARVE_OUTS = frozenset({"tests/test_quality_gate.py"})

# --- the places of the docs (QS-617) ----------------------------------------

# The same in every project. ``docs/product/`` says what the product is and
# how it works: product. A page there with a ``covers:`` list in its
# frontmatter is a code doc, tied to the source it describes, which
# ``check_doc_drift.py`` keeps in step with it.
CODE_DOCS_ROOT = "docs/product/"
# ``docs/project/`` says how work is done here: factory.
PROJECT_DOCS_ROOT = "docs/project/"
# The pages the harness names. A render stops without the required ones; an
# agent is told of an optional one only when it exists (``render_agents.py``).
REQUIRED_PAGES = (
    f"{PROJECT_DOCS_ROOT}context.md",
    f"{PROJECT_DOCS_ROOT}rules.md",
    f"{CODE_DOCS_ROOT}principles.md",
)
OPTIONAL_PAGES = (
    f"{CODE_DOCS_ROOT}index.md",
    f"{CODE_DOCS_ROOT}architecture.md",
    f"{PROJECT_DOCS_ROOT}quality-gate.md",
)

_FACTORY_PREFIXES = (
    "SPHarness/",
    ".sph/",
    "scripts/",
    ".claude/",
    ".github/",
    PROJECT_DOCS_ROOT,
)

# Repo-root files that configure the development environment, not the
# shipped integration.
_FACTORY_BASENAMES = frozenset(
    {
        "CLAUDE.md",
        ".gitignore",
        "pyproject.toml",
        "setup.cfg",
        "requirements.txt",
        "requirements_test.txt",
        "pytest.ini",
        "setenv.sh",
    }
)

# What a release ships (QS-612): the package, and the top-level file that
# describes it to HACS, `hacs.json` (review-fix #01). The rest of the
# product, its tests and docs, is not shipped.
_SHIPPED_PREFIXES = ("custom_components/",)
_SHIPPED_BASENAMES = frozenset({"hacs.json"})

_PRODUCT_PREFIXES = (
    *_SHIPPED_PREFIXES,
    CODE_DOCS_ROOT,
    "tests/",
)

# Enumerated neutrality (silent): every task commits its story;
# `LICENSE` belongs to the repo, not a target (review-fix #01).
_NEUTRAL_PREFIXES = ("docs/stories/",)
_NEUTRAL_BASENAMES = frozenset({"README.md", "LICENSE"})


def classify(path: str) -> str:
    """Classify a repo-relative path: product | factory | neutral | unknown.

    ``"neutral"`` is *enumerated* neutrality (silent); ``"unknown"`` is
    fallthrough (nothing matched), which the gate prints as an FYI line
    so the fail-open set stays visible (review N-5/PC-09).
    """
    if path in _FACTORY_CARVE_OUTS:
        return "factory"
    if path.startswith(_FACTORY_PREFIXES):
        return "factory"
    if path.startswith(_NEUTRAL_PREFIXES):
        return "neutral"
    if path.startswith(_PRODUCT_PREFIXES):
        return "product"
    if "/" not in path:
        if path in _FACTORY_BASENAMES:
            return "factory"
        if path in _SHIPPED_BASENAMES:
            return "product"
        if path in _NEUTRAL_BASENAMES:
            return "neutral"
    return "unknown"


def is_shipped(path: str) -> bool:
    """Whether a release ships the repo-relative ``path``: a change to it is released, not only merged."""
    return path.startswith(_SHIPPED_PREFIXES) or path in _SHIPPED_BASENAMES


# --- parse_axes() ----------------------------------------------------------


def _single_axis_value(labels: list[str], axis: str, values: tuple[str, ...]) -> str:
    """Return the axis value iff exactly one label of that axis is present."""
    found = [v for v in values if f"{axis}:{v}" in labels]
    return found[0] if len(found) == 1 else ""


def parse_axes(labels: list[str]) -> dict[str, str]:
    """Parse the two axes (+ derived ``lane``) out of raw label names.

    Best-effort and never-raising: an absent or ambiguous (multi-label)
    axis yields ``""``, and so does a single label holding an unknown
    value. ``lane`` is ``{kind}-{target}`` when both axes are set, ``""``
    otherwise. Any other label is never read (QS-473: a former third
    axis is an unknown label like any other).
    """
    kind = _single_axis_value(labels, "kind", KINDS)
    target = _single_axis_value(labels, "target", TARGETS)
    lane = f"{kind}-{target}" if kind and target else ""
    return {"kind": kind, "target": target, "lane": lane}


# --- validate_declaration(): THE truth table (story D1) --------------------


def validate_declaration(labels: list[str]) -> tuple[bool, list[str], str]:
    """Validate an issue's lane declaration; return ``(ok, missing, message)``.

    Rules (exactly one place — three consumers): exactly one
    ``target:*`` and exactly one ``kind:*``, each holding a known value,
    whatever other labels are present (QS-473).

    ``missing`` lists the invalid-or-missing axis names (``"target"``
    and/or ``"kind"``). ``message``'s remediation is **executable
    verbatim** (review-fix #01): every printed ``gh issue edit`` command
    contains only concrete labels — ``--remove-label`` for duplicate-axis
    labels (remove all, then re-add the chosen one) and for a single
    label holding an unknown value. Axes whose value is the user's choice
    are prose (``kind:bug / kind:feature``), never ``a|b`` alternatives
    baked into a command. The one placeholder is ``<N>`` — callers
    substitute the issue number (``message.replace("<N>", str(issue))``).
    """
    axes = parse_axes(labels)

    def _axis_labels(axis: str) -> list[str]:
        return sorted(lb for lb in labels if lb.startswith(f"{axis}:"))

    missing: list[str] = []
    problems: list[str] = []
    remove: list[str] = []  # concrete labels to remove (executable)
    choose: list[str] = []  # user-chosen additions, described in prose

    def _check_axis(axis: str, choices: str) -> None:
        present = _axis_labels(axis)
        if len(present) > 1:
            missing.append(axis)
            problems.append(f"exactly one {axis}:* label is required ({len(present)} present: {', '.join(present)})")
            remove.extend(present)
            choose.append(f"exactly one of {choices}")
        elif not axes[axis]:
            missing.append(axis)
            problems.append(f"exactly one {axis}:* label is required")
            # Review-fix #02: a single NON-CANONICAL value (`kind:chore`,
            # `target:banana`) lands here — len==1 but `parse_axes`
            # yields "". Without removing the stray label, obeying the
            # printed remediation produced a duplicate-axis failure on
            # the next run (a guaranteed second round-trip).
            remove.extend(present)
            choose.append(f"exactly one of {choices}")

    _check_axis("target", "target:product / target:factory")
    _check_axis("kind", "kind:bug / kind:feature")

    if not missing:
        return True, [], ""

    lines = ["incomplete lane declaration: " + "; ".join(problems)]
    if remove:
        lines.append("fix with (run exactly as printed):")
        lines.append(f'  gh issue edit <N> --remove-label "{",".join(remove)}"')
    if choose:
        lines.append("then add, via gh issue edit <N> --add-label, with the user's chosen value substituted:")
        lines.extend(f"  {item}" for item in choose)
    return False, missing, "\n".join(lines)


# --- ad-hoc classification query (AC-10) -----------------------------------


def main(argv: list[str]) -> None:
    """Print ``<classification>\\t<path>`` for each path argument."""
    if not argv:
        sys.stderr.write("usage: targets.py <path> [<path> ...]\n")
        raise SystemExit(2)
    for path in argv:
        print(f"{classify(path)}\t{path}")


if __name__ == "__main__":
    main(sys.argv[1:])

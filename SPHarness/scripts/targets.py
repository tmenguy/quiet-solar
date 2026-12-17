#!/usr/bin/env python3
"""Lane domain module: axes, declaration validity, path targets.

Single machine-readable source of truth for the lane model — 4 lanes =
{bug, feature} x {product, factory}, declared by exactly one ``kind:*``
and exactly one ``target:*`` label. The reasons of the model are in
``SPHarness/docs/lane-model.md``. Three consumers in-repo: the lane
check, ``fetch_issue.py`` and ``setup_task.py`` (declaration validation).
The declaration-validity rule lives HERE and only here (one truth table).

:class:`Classes` is the repository's one path classifier: the lane check, the
doc-drift check and the selection of the harness's tests use it. The
project says its own paths in the setting ``paths``
(``project_settings.paths``), read from the tree whose files are
classified; the places the harness has in every project are here.
Standard library only, with its siblings: CI runs the lane check on a
bare interpreter.

Ad-hoc classification query::

    python SPHarness/scripts/targets.py <path> [<path> ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

import project_settings  # type: ignore[import-not-found]
import task_names  # type: ignore[import-not-found]

# The tree that holds this script, which the query above classifies for.
REPO_ROOT = Path(__file__).resolve().parents[2]

KINDS = ("bug", "feature")
TARGETS = ("product", "factory")

# --- the places of the docs ------------------------------------------------

# The same in every project. ``docs/product/`` says what the product is and
# how it works: product. A page there with a ``covers:`` list in its
# frontmatter is a code doc, tied to the source it describes, which
# ``check_doc_drift.py`` keeps in step with it.
CODE_DOCS_ROOT = "docs/product/"
# ``docs/project/`` says how work is done here: factory.
PROJECT_DOCS_ROOT = "docs/project/"
# The pages the harness names. A render stops without the required ones; an
# agent is told of an optional one only when it exists (``render_agents.py``).
# The project's part of the method's rules has a name of its own:
# ``check_project.py`` reads its sections.
PROJECT_RULES = f"{PROJECT_DOCS_ROOT}rules.md"
REQUIRED_PAGES = (
    f"{PROJECT_DOCS_ROOT}context.md",
    PROJECT_RULES,
    f"{CODE_DOCS_ROOT}principles.md",
)
OPTIONAL_PAGES = (
    f"{CODE_DOCS_ROOT}index.md",
    f"{CODE_DOCS_ROOT}architecture.md",
    f"{PROJECT_DOCS_ROOT}quality-gate.md",
)

# --- Classes: the closest entry decides -------------------------------------

# The places the harness has in every project, and their class; no setting lists them. The agents' entry files are
# among them: each tool looks for its own at the root. So is the file where git declares the submodules: the harness may
# be one.
FACTORY_PLACES = ("SPHarness/", ".sph/", ".claude/", PROJECT_DOCS_ROOT, "AGENTS.md", "CLAUDE.md", ".gitmodules")
_PLACES = {
    **dict.fromkeys(FACTORY_PLACES, "factory"),
    CODE_DOCS_ROOT: "product",
    f"{task_names.STORY_DIR}/": "neutral",
}


def paths(tree: str | Path) -> dict[str, list[str]]:
    """The setting ``paths`` of ``tree``, none of whose entries is one of the harness's own places.

    Raises ``project_settings.SettingsError`` as ``project_settings.paths`` does.
    """
    return project_settings.paths(tree, _PLACES)


class Classes:
    """The classes of one tree's paths, its setting ``paths`` read once: build one for a list, not one per path.

    Raises what :func:`paths` raises.
    """

    def __init__(self, tree: str | Path) -> None:
        self._entries = {place.rstrip("/"): kind for place, kind in _PLACES.items()}
        self._entries.update({entry.rstrip("/"): name for name, listed in paths(tree).items() for entry in listed})

    def _closest(self, path: str) -> str | None:
        """The list of ``paths``, or the class of the harness's place, whose entry covers ``path`` most closely: an
        entry covers itself and all that is below it."""
        where = path.rstrip("/")
        while where:
            if where in self._entries:
                return self._entries[where]
            where = where.rpartition("/")[0]
        return None

    def classify(self, path: str) -> str:
        """Classify a repo-relative path: product | factory | neutral | unknown.

        ``"neutral"`` is *enumerated* neutrality (silent); ``"unknown"`` is
        fallthrough (no entry covers the path), which the gate prints as an
        FYI line so the fail-open set stays visible.
        """
        found = self._closest(path)
        return "product" if found == "shipped" else found or "unknown"

    def is_shipped(self, path: str) -> bool:
        """Whether a release ships the path: a change to it is released, not only merged."""
        return self._closest(path) == "shipped"


def require_classes(tree: str | Path) -> Classes:
    """The :class:`Classes` of ``tree``; on a ``SettingsError``, print the stop and exit 2. Only a script's ``main``
    calls it, before its first side effect."""
    try:
        return Classes(tree)
    except project_settings.SettingsError as exc:
        raise task_names.stop(exc) from None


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
    otherwise. Any other label is never read.
    """
    kind = _single_axis_value(labels, "kind", KINDS)
    target = _single_axis_value(labels, "target", TARGETS)
    lane = f"{kind}-{target}" if kind and target else ""
    return {"kind": kind, "target": target, "lane": lane}


# --- validate_declaration(): THE truth table --------------------------------


def validate_declaration(labels: list[str]) -> tuple[bool, list[str], str]:
    """Validate an issue's lane declaration; return ``(ok, missing, message)``.

    Rules (exactly one place — three consumers): exactly one
    ``target:*`` and exactly one ``kind:*``, each holding a known value,
    whatever other labels are present.

    ``missing`` lists the invalid-or-missing axis names (``"target"``
    and/or ``"kind"``). ``message``'s remediation is **executable
    verbatim**: every printed ``gh issue edit`` command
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
            # A single NON-CANONICAL value (`kind:chore`,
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


# --- ad-hoc classification query --------------------------------------------


def main(argv: list[str]) -> None:
    """Print ``<classification>\\t<path>`` for each path argument."""
    if not argv:
        sys.stderr.write("usage: targets.py <path> [<path> ...]\n")
        raise SystemExit(2)
    classes = require_classes(REPO_ROOT)
    for path in argv:
        print(f"{classes.classify(path)}\t{path}")


if __name__ == "__main__":
    main(sys.argv[1:])

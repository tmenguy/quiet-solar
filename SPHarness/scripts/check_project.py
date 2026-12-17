#!/usr/bin/env python3
"""Say what the project lacks for the harness to work in it, and what to do about each thing.

It looks at the tree that holds it and changes nothing there. One line for
each thing:

- ``ok: <thing>``
- ``missing: <thing> — <what to do>``
- ``skipped: <thing> — <why>``: it needs something that is missing, or an
  answer that did not come;
- ``note: <thing> — <what it means>``: a choice of the project, never a
  failure.

The last line is ``nothing is missing``, exit 0, or ``<n> missing``, exit 1.
What each thing is for, and how to write it, is in
``SPHarness/docs/install.md``.

It runs no test of the project, but it starts its ``verify.sh`` with a verb
that does not exist, which must do nothing and exit 2.

The issue forms and the agents need the harness's packages: started on an
interpreter that lacks them, the script runs itself again on ``.sph/venv``
(``harness_env.reach``). With no environment the list is whole all the same:
the environment is missing, and these two are skipped.

Usage::

    python SPHarness/scripts/check_project.py
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, NamedTuple

import bricks  # type: ignore[import-not-found]
import harness_env  # type: ignore[import-not-found]
import harness_submodule  # type: ignore[import-not-found]
import issue_links  # type: ignore[import-not-found]
import project_settings  # type: ignore[import-not-found]
import sync_project  # type: ignore[import-not-found]
import targets  # type: ignore[import-not-found]
import task_base  # type: ignore[import-not-found]
import task_names  # type: ignore[import-not-found]

import utils  # type: ignore[import-not-found]

HARNESS = Path(__file__).resolve().parents[1]
REPO_ROOT = HARNESS.parent
# The packages that the issue forms and the agents need.
PACKAGES = ("jinja2", "yaml")

SETTINGS = project_settings.SETTINGS_FILES[0]
METHOD_RULES = "SPHarness/docs/rules.md"
# The sections an agent is sent to, and the one that has no heading of the method's.
REQUIRED_SECTIONS = ("Lanes", "The quality gate", "Doc maintenance")
OWN_SECTION = "Product rules"
# Each entry file, and the line it must hold.
ENTRY_FILES = (("AGENTS.md", "@SPHarness/docs/method.md"), ("CLAUDE.md", "@AGENTS.md"))
BRICKS_PAGE = "SPHarness/docs/project-scripts.md"
# The one file of the issue forms' directory that is no form.
CONFIG = "config.yml"
UNKNOWN_VERB = "no-such-verb"
# The bricks a project may go without, and what it then goes without.
OPTIONAL_BRICKS = {
    bricks.WORKTREE: "a new worktree takes nothing from the main checkout",
    bricks.AFTER_MERGE: "nothing is done after a merge",
    bricks.RELEASE: "a release is refused",
}

OK, MISSING, SKIPPED, NOTE = "ok", "missing", "skipped", "note"


class Line(NamedTuple):
    """What is said of one thing."""

    state: str
    thing: str
    more: str = ""

    def __str__(self) -> str:
        return f"{self.state}: {self.thing}" + (f" — {self.more}" if self.more else "")


def _first_line(result: subprocess.CompletedProcess[str]) -> str:
    """The first line a failed command wrote on stderr: the cause, before what it advises or quotes."""
    return next(iter(result.stderr.strip().splitlines()), f"exit {result.returncode}")


def _text(path: Path) -> str:
    """The text of a page, whatever its bytes; nothing when it cannot be read."""
    try:
        return path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return ""


# --------------------------------------------------------------------------- #
# The settings and the pages
# --------------------------------------------------------------------------- #


def _settings(root: Path) -> list[Line]:
    """Every key the harness reads, each error once."""
    if not os.path.lexists(root / SETTINGS):
        return [Line(MISSING, SETTINGS, "write it, with at least project_prefix and paths")]
    errors: dict[str, None] = {}

    def read(getter: Callable[..., Any], *args: Any) -> Any:
        try:
            return getter(*args)
        except project_settings.SettingsError as exc:
            errors[str(exc).removeprefix(f"{root}{os.sep}")] = None
            return None

    names = read(lambda: task_names.names(main=root))
    read(targets.paths, root)
    read(project_settings.load, root)
    if names is None:
        read(project_settings.base_branch, root)
        read(project_settings.project_terms, root)
    else:
        read(task_base.setting, root, names)
        read(project_settings.project_terms, root, names.prefix_in)
    return [Line(MISSING, *error.split(": ", 1)) for error in errors] or [Line(OK, SETTINGS)]


def _pages(root: Path) -> list[Line]:
    what = f'write it: {METHOD_RULES}, "Sources of truth", says what it holds'
    return [Line(OK, page) if (root / page).is_file() else Line(MISSING, page, what) for page in targets.REQUIRED_PAGES]


def sections(text: str) -> list[tuple[str, str]]:
    """Each ``## `` heading of a page with the text under it, in order; a fenced block holds no heading."""
    parts = re.split(r"^## (.+)$", issue_links.without_fences(text), flags=re.MULTILINE)
    return [(parts[i].strip(), parts[i + 1]) for i in range(1, len(parts), 2)]


def _rules(root: Path) -> list[Line]:
    """The project's part of the rules: the sections an agent is sent to, and where each says it comes from."""
    thing = f"{targets.PROJECT_RULES}, its sections"
    if not (root / targets.PROJECT_RULES).is_file():
        return [Line(SKIPPED, thing, f"{targets.PROJECT_RULES} is missing")]
    method = {heading for heading, _ in sections(_text(HARNESS / "docs" / "rules.md"))}
    found = sections(_text(root / targets.PROJECT_RULES))
    counts = Counter(heading for heading, _ in found)

    def opening(heading: str) -> str:
        return f'[{METHOD_RULES}](../../{METHOD_RULES}) "{heading}"'

    problems = {
        heading: f"add it, opening on {opening(heading)}" for heading in REQUIRED_SECTIONS if heading not in counts
    }
    for heading, body in found:
        first = " ".join(body.strip().split("\n\n", 1)[0].split())
        if counts[heading] > 1:
            problems[heading] = "it is there twice: keep one"
        elif heading == OWN_SECTION:
            continue
        elif heading not in method:
            problems[heading] = f'{METHOD_RULES} has no such heading: use one of its own, or "{OWN_SECTION}"'
        elif opening(heading) not in first:
            problems[heading] = f"open it on {opening(heading)}"
    return [
        Line(MISSING, f'{targets.PROJECT_RULES}, section "{heading}"', what) for heading, what in problems.items()
    ] or [Line(OK, thing)]


def _entry_files(root: Path) -> Iterator[Line]:
    """Each holds its line, outside any fence; ``CLAUDE.md`` may hold more, which is said."""
    for name, wanted in ENTRY_FILES:
        text = _text(root / name)
        there = wanted in [line.rstrip() for line in issue_links.without_fences(text).splitlines()]
        yield Line(OK, name) if there else Line(MISSING, name, f"it must hold, on a line of its own: {wanted}")
        if name == "CLAUDE.md" and any(line.strip() not in ("", wanted) for line in text.splitlines()):
            yield Line(
                NOTE,
                name,
                "it holds more than its line: instructions for every tool belong in AGENTS.md, only what is specific "
                "to Claude Code stays here",
            )


# --------------------------------------------------------------------------- #
# The bricks
# --------------------------------------------------------------------------- #


def _brick(root: Path, name: str) -> Line | None:
    """A brick that is there: ``bash`` can read it. ``None`` when it is not there."""
    brick = bricks.find(root, name)
    if brick is None:
        return None
    thing = f"{bricks.DIRECTORY}/{name}"
    try:
        result = subprocess.run(
            ["bash", "-n", str(brick)], capture_output=True, text=True, errors="replace", check=False
        )
    except OSError as exc:
        return Line(MISSING, thing, f"bash cannot be started ({exc})")
    return (
        Line(OK, thing)
        if result.returncode == 0
        else Line(MISSING, thing, f"bash cannot read it: {_first_line(result)}")
    )


def _bricks(root: Path) -> Iterator[Line]:
    verify = _brick(root, bricks.VERIFY)
    thing = f"{bricks.DIRECTORY}/{bricks.VERIFY}"
    if verify is None:
        yield Line(MISSING, thing, f"write it: {BRICKS_PAGE} says what it does")
    elif verify.state == MISSING:
        yield verify
    else:
        code = bricks.run(bricks.path(root, bricks.VERIFY), UNKNOWN_VERB, tree=root, capture=True).returncode
        what = f"an unknown verb must do nothing and exit 2 ({BRICKS_PAGE}), not {code}"
        yield verify if code == 2 else Line(MISSING, thing, what)
    for name, without in OPTIONAL_BRICKS.items():
        yield _brick(root, name) or Line(OK, f"{bricks.DIRECTORY}/{name}, absent: {without}")


# --------------------------------------------------------------------------- #
# What sync_project.py writes
# --------------------------------------------------------------------------- #

_TO_SYNC = {
    sync_project.MISSING: "",
    sync_project.DIFFERS: "it is not what the harness gives; ",
    sync_project.LEFT_OVER: "the harness no longer gives it; ",
}


def _ignored(root: Path) -> list[Line]:
    """The files to commit that git ignores, each with the pattern that hides it; a tracked file is never ignored."""
    paths = [*sync_project.written_paths(sync_project.INSTALL), SETTINGS]
    thing = "what git ignores"
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "check-ignore", "-v", "-z", "--stdin"],
            input="\0".join(paths),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return [Line(MISSING, thing, f"git cannot be started ({exc})")]
    if result.returncode not in (0, 1):
        return [Line(MISSING, thing, f"git cannot say it: {_first_line(result)}")]
    fields = result.stdout.split("\0")
    matches = zip(fields[0::4], fields[1::4], fields[2::4], fields[3::4], strict=False)
    return [
        Line(MISSING, f"{path}, in git", f"git ignores it, by {pattern} ({source}:{line}): change that pattern")
        for source, line, pattern, path in matches
        if not pattern.startswith("!")
    ]


def _installed(root: Path) -> list[Line]:
    found = sync_project.plan(root, sync_project.INSTALL)
    lines = [
        *(Line(MISSING, c.path, f"{_TO_SYNC[c.state]}run: {sync_project.COMMAND}") for c in found.changes),
        *(Line(MISSING, problem.path, problem.reason) for problem in found.problems),
        *_ignored(root),
    ]
    return lines or [Line(OK, "what sync_project.py writes")]


def _submodule(root: Path) -> Iterator[Line]:
    """When ``SPHarness/`` is a submodule: whether its files are the ones that the project records, in its index,
    and whether the project fetches without it."""
    if not harness_submodule.is_submodule(root):
        return
    thing = f"{harness_submodule.NAME}/, at the commit the project records"
    try:
        what = harness_submodule.off_record(root)
    except harness_submodule.GitError as exc:
        what = str(exc)
    yield Line(MISSING, thing, what) if what else Line(OK, thing)
    thing = f".gitmodules, no fetch of {harness_submodule.NAME}/ with the project"
    what = harness_submodule.fetches_alone(root)
    yield Line(MISSING, thing, what) if what else Line(OK, thing)


# --------------------------------------------------------------------------- #
# What needs the harness's packages
# --------------------------------------------------------------------------- #

ENVIRONMENT = "the harness's environment (.sph/venv)"


def _environment(root: Path) -> Line:
    if not os.access(harness_env.interpreter(root), os.X_OK):
        return Line(MISSING, ENVIRONMENT, f"run: {harness_env.SETUP}")
    for package in PACKAGES:
        try:
            importlib.import_module(package)
        except ImportError:
            return Line(MISSING, ENVIRONMENT, f"it lacks {package}; run: {harness_env.SETUP}")
    return Line(OK, ENVIRONMENT)


def _yaml(path: Path) -> tuple[Any, str]:
    """What the file holds, and why it cannot be read: one of the two is empty."""
    import yaml  # type: ignore[import-untyped]  # noqa: PLC0415 - the environment is checked first

    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")), ""
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return None, f"it cannot be read: {' '.join(str(exc).split())}"


def _lane_problem(form: Any, lane: str | None) -> str:
    """What is wrong with the labels of an issue form, whose lane is ``lane`` when the harness gives it."""
    given = form.get("labels") if isinstance(form, dict) else None
    # GitHub takes a list, or one string with commas.
    labels = [label.strip() for label in given.split(",")] if isinstance(given, str) else given
    labels = [label for label in labels if isinstance(label, str)] if isinstance(labels, list) else []
    if targets.validate_declaration(labels)[0] and lane in (None, targets.parse_axes(labels)["lane"]):
        return ""
    if lane is None:
        return "its labels must declare one lane: kind:bug or kind:feature, and target:product or target:factory"
    kind, target = lane.split("-")
    return f"its labels must declare its lane: kind:{kind} and target:{target}, and no other kind or target"


def _forms(root: Path) -> Iterator[Line]:
    """Every form that is there, the project's own too: an issue opened without its lane stops the setup of its task.
    A missing one is said by :func:`_installed`."""
    directory, pattern, where = sync_project.FORMS
    given = {path.name for path in (sync_project.INSTALL / directory).glob(pattern)}
    for path in sorted((root / where).glob("*")):
        if path.suffix not in (".yml", ".yaml") or path.name == CONFIG:
            continue
        form, problem = _yaml(path)
        problem = problem or _lane_problem(form, path.stem if path.name in given else None)
        yield Line(MISSING if problem else OK, f"{where}/{path.name}", problem)


def _config(root: Path) -> Path:
    return root / sync_project.FORMS[2] / CONFIG


def _blank_issues(root: Path) -> Iterator[Line]:
    """Whether they are on; a missing file is said by :func:`_installed`."""
    path = _config(root)
    if not path.exists():
        return
    config, problem = _yaml(path)
    if problem:
        yield Line(NOTE, "blank issues", f"{path.name}: {problem}")
    elif isinstance(config, dict) and config.get("blank_issues_enabled") is False:
        yield Line(OK, "blank issues, off")
    else:
        yield Line(
            NOTE, "blank issues", "they are on: an issue opened so has no lane, and the setup of its task asks for it"
        )


def _agents(root: Path) -> Line:
    """The render of the agents, with no task, in a directory of its own."""
    import render_agents  # type: ignore[import-not-found]  # noqa: PLC0415 - the environment is checked first

    try:
        context = render_agents.build_render_context(root, bound=False, fetch=False)
        with tempfile.TemporaryDirectory(prefix="sph-agents-") as directory:
            render_agents.render_all(root, context=context, out_root=directory)
    except render_agents.RenderError as exc:
        return Line(MISSING, "the agents", f"they cannot be rendered: {exc}")
    return Line(OK, "the agents")


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #


def installation(root: Path) -> Iterator[Line]:
    """What the tree ``root`` holds and lacks: everything but the labels, which GitHub holds."""
    settings, pages, environment = _settings(root), _pages(root), _environment(root)
    yield from settings
    yield from pages
    yield from _rules(root)
    yield from _entry_files(root)
    yield from _bricks(root)
    yield from _installed(root)
    yield from _submodule(root)
    if environment.state == MISSING:
        yield Line(SKIPPED, "the labels of the issue forms", f"{ENVIRONMENT} is missing")
        if _config(root).exists():
            yield Line(SKIPPED, "blank issues", f"{ENVIRONMENT} is missing")
    else:
        yield from _forms(root)
        yield from _blank_issues(root)
    yield environment
    lacking = [line.thing for line in (*settings, *pages, environment) if line.state == MISSING]
    yield Line(SKIPPED, "the agents", f"missing: {', '.join(lacking)}") if lacking else _agents(root)


def labels(root: Path) -> list[Line]:
    """The labels that declare a lane, in the repository on GitHub."""
    wanted = [
        f"{axis}:{value}" for axis, values in (("kind", targets.KINDS), ("target", targets.TARGETS)) for value in values
    ]
    reason = ""
    try:
        result = utils.run_gh(
            ["label", "list", "--json", "name", "--limit", "1000"], check=False, cwd=str(root), stdin=subprocess.DEVNULL
        )
        there = {label["name"] for label in json.loads(result.stdout)} if result.returncode == 0 else set()
        reason = "" if result.returncode == 0 else _first_line(result)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        reason = f"gh gave no answer that can be read ({exc})"
    if reason:
        return [Line(SKIPPED, "the labels of the lanes on GitHub", reason)]
    return [
        Line(OK, f"label {name}") if name in there else Line(MISSING, f"label {name}", f"run: gh label create {name}")
        for name in wanted
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="check_project.py", description="Say what this project lacks for the harness to work in it."
    )
    parser.parse_args(argv)
    missing = 0
    for lines in (installation(REPO_ROOT), labels(REPO_ROOT)):
        for line in lines:
            print(line)
            missing += line.state == MISSING
    print(f"{missing} missing" if missing else "nothing is missing")
    return 1 if missing else 0


if __name__ == "__main__":
    for needed in PACKAGES:
        harness_env.reach(needed)
    sys.exit(main())
